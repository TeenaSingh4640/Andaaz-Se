"""Tests for automatic recipe classification (sweet/savory, cooking time) and custom folders."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.lambdas.api_handlers import create_app
from backend.shared.classifier import classify_recipe
from backend.shared.store import InMemoryRecipeStore


def test_classifier_detects_sweet_and_savory_and_cook_time():
    sweet = classify_recipe(
        title="Italian Hot Chocolate",
        transcript="melt dark chocolate with milk and sugar for 10 min",
        ingredients=["chocolate", "milk", "sugar"],
    )
    assert sweet["dish_type"] == "sweet"
    assert sweet["cooking_time_bucket"] == "Quick (Under 15 min)"
    assert sweet["estimated_cook_minutes"] == 10
    assert sweet["folder"] == "Sweet · Quick (Under 15 min)"

    savory = classify_recipe(
        title="Gajar Dal Tadka",
        transcript="boil dal with haldi and namak for 25 minutes then add jeera pyaaz tadka",
        ingredients=["dal", "pyaaz", "jeera", "namak"],
    )
    assert savory["dish_type"] == "savory"
    assert savory["cooking_time_bucket"] == "Medium (15-30 min)"
    assert savory["estimated_cook_minutes"] == 25
    assert savory["folder"] == "Savory · Medium (15-30 min)"


def test_classifier_preserves_user_override():
    existing = {
        "dish_type": "sweet",
        "cooking_time_bucket": "Slow Cook (30+ min)",
        "estimated_cook_minutes": 45,
        "folder": "Winter Specials",
        "custom_folder": "Winter Specials",
        "user_overridden": True,
    }
    res = classify_recipe(title="Dal Tadka", transcript="namak jeera", existing=existing)
    assert res == existing


def test_api_list_organize_and_custom_folders():
    store = InMemoryRecipeStore()
    app = create_app(store=store)
    client = TestClient(app)
    hdr = {"x-demo-user-id": "family_org_1"}

    # Create two recipes for this user
    r1 = client.post(
        "/recipes/upload-url",
        headers=hdr,
        json={"title": "Hot Chocolate", "filename": "choco.mp4", "consent_given": True},
    ).json()["recipe_id"]
    r2 = client.post(
        "/recipes/upload-url",
        headers=hdr,
        json={"title": "Dal Tadka", "filename": "dal.mp4", "consent_given": True},
    ).json()["recipe_id"]

    # Create a custom folder
    f_res = client.post("/folders", headers=hdr, json={"name": "Weekend Specials"})
    assert f_res.status_code == 200
    assert "Weekend Specials" in f_res.json()["custom_folders"]

    # List recipes
    lst = client.get("/recipes", headers=hdr)
    assert lst.status_code == 200
    assert len(lst.json()["recipes"]) == 2
    assert "Weekend Specials" in lst.json()["custom_folders"]

    # User overrides r1 classification and moves it to a new custom folder on a whim
    org = client.patch(
        f"/recipes/{r1}/organize",
        headers=hdr,
        json={
            "dish_type": "sweet",
            "cooking_time_bucket": "Quick (Under 15 min)",
            "estimated_cook_minutes": 12,
            "custom_folder": "Dadi's Drinks",
        },
    )
    assert org.status_code == 200
    cls = org.json()["classification"]
    assert cls["dish_type"] == "sweet"
    assert cls["custom_folder"] == "Dadi's Drinks"
    assert cls["folder"] == "Dadi's Drinks"
    assert cls["user_overridden"] is True

    # Guest cannot organize or list private recipes
    assert client.get("/recipes").status_code == 403
    assert client.patch(f"/recipes/{r2}/organize", json={"dish_type": "sweet"}).status_code == 403


def test_global_english_recipe_extracts_ingredients_without_hardcoding():
    from backend.agents.recipe_agent import RecipeWriterAgent
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.lambdas.confidence_gate import evaluate_moment_gate
    from backend.lambdas.moment_detector import detect_moments_from_transcript
    from backend.shared.calibration import resolve_calibrated_quantity
    from backend.shared.config import load_config
    from backend.shared.schemas import VerifiedMoment

    words = [
        ("pour", 0.2), ("milk", 0.6), ("into", 1.0), ("pan", 1.4),
        ("melt", 4.0), ("chocolate", 4.5), ("and", 5.0), ("butter", 5.4),
        ("add", 8.0), ("cocoa", 8.4), ("powder", 8.8), ("and", 9.2), ("vanilla", 9.6),
    ]
    asr = {
        "results": {
            "transcripts": [{"transcript": " ".join(w for w, _ in words)}],
            "items": [
                {
                    "type": "pronunciation",
                    "start_time": f"{t:.2f}",
                    "end_time": f"{t + 0.3:.2f}",
                    "alternatives": [{"confidence": "0.95", "content": w}],
                }
                for w, t in words
            ],
        }
    }
    moments = detect_moments_from_transcript("rec_choco", asr)
    assert len(moments) >= 3

    cfg = load_config()
    vision_agent = CulinaryInsightAgent(config=cfg)
    verified = []
    for m in moments:
        vis = vision_agent.analyze_moment(moment=m, family_id="fam_1", frames_bytes=[])
        gate = evaluate_moment_gate(m, vis)
        qty = resolve_calibrated_quantity(spoken_text=m.spoken_text, vision=vis)
        verified.append(VerifiedMoment(moment=m, vision=vis, gate=gate, calibrated_quantity=qty))

    pub = RecipeWriterAgent(config=cfg).write_recipe(
        recipe_id="rec_choco",
        title="Italian Hot Chocolate",
        owner_id="fam_1",
        verified_moments=verified,
    )
    ing_names = {i.name for i in pub.ingredients}
    assert len(ing_names) >= 3
    assert any("milk" in n for n in ing_names)
    assert any("chocolate" in n for n in ing_names)
    assert any("cocoa" in n for n in ing_names)
