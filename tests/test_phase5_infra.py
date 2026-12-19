"""Phase 5 tests: SAM template, Step Functions ASL, and DynamoDB/S3 integration."""

from __future__ import annotations

import json
from pathlib import Path

import boto3
import yaml
from moto import mock_aws

from backend.shared.config import AppConfig
from backend.shared.store import DynamoRecipeStore
from infrastructure.localstack_bootstrap import bootstrap_localstack

ROOT = Path(__file__).resolve().parents[1]


def test_step_functions_asl_structure():
    asl = json.loads((ROOT / "infrastructure" / "statemachine" / "pipeline.asl.json").read_text())
    states = asl["States"]
    vrm = states["VisionReadMap"]
    assert vrm["Type"] == "Map"
    assert vrm["MaxConcurrency"] == 10
    assert vrm["ItemReader"]["Resource"] == "arn:aws:states:::s3:getObject"
    assert vrm["ItemProcessor"]["ProcessorConfig"]["Mode"] == "DISTRIBUTED"
    assert "ExtractMomentFrames" in vrm["ItemProcessor"]["States"]
    assert "VisionReadMoment" in vrm["ItemProcessor"]["States"]
    assert states["WaitForHumanReview"]["Resource"] == "arn:aws:states:::lambda:invoke.waitForTaskToken"
    assert states["NeedsHumanChoice"]["Choices"][0]["Variable"] == "$.gate.needs_human"


def test_sam_template_has_core_resources():
    # Parse YAML ignoring CloudFormation intrinsic tags (!Ref, !GetAtt, !Sub)
    class CfnLoader(yaml.SafeLoader):
        pass

    for tag in ("!Ref", "!GetAtt", "!Sub", "!If", "!Equals", "!Not", "!Select", "!Split"):
        CfnLoader.add_constructor(tag, lambda loader, node: {tag: loader.construct_scalar(node) if isinstance(node, yaml.ScalarNode) else loader.construct_sequence(node)})

    tpl = yaml.load((ROOT / "infrastructure" / "template.yaml").read_text(), Loader=CfnLoader)
    resources = tpl["Resources"]
    assert "MediaBucket" in resources
    assert resources["MediaBucket"]["Properties"]["PublicAccessBlockConfiguration"]["BlockPublicAcls"] is True
    assert "RecipeGuardrail" in resources
    assert "FamilyUserPool" in resources
    assert resources["PrepareFunction"]["Properties"]["PackageType"] == "Image"
    assert resources["ExtractFramesFunction"]["Properties"]["PackageType"] == "Image"
    assert "AndaazSeStateMachine" in resources


def test_dynamo_store_and_bootstrap_with_moto():
    cfg = AppConfig(
        aws_region="ap-south-1",
        s3_bucket="andaaz-test-bucket",
        recipes_table="AndaazSeRecipes",
        moments_table="AndaazSeMoments",
        dadi_units_table="DadiUnits",
        state_machine_arn="",
        bedrock_vision_model_id="apac.amazon.nova-pro-v1:0",
        bedrock_text_model_id="apac.amazon.nova-lite-v1:0",
        bedrock_guardrail_id=None,
        bedrock_guardrail_version=None,
        use_mock_llm=False,
        localstack_endpoint=None,
        transcribe_vocab_name="andaaz-se-hinglish-vocab",
    )
    with mock_aws():
        bootstrap_localstack(cfg)
        store = DynamoRecipeStore(cfg)
        store.save_recipe({"recipe_id": "r1", "owner_id": "u1", "status": "UPLOADED"})
        store.save_moment({"recipe_id": "r1", "moment_id": "m1", "status": "NEEDS_HUMAN"})
        store.save_dadi_unit({"family_id": "u1", "unit_name": "dadi_mutthi", "equivalent_g": 28})

        assert store.get_recipe("r1")["status"] == "UPLOADED"
        assert len(store.get_moments("r1")) == 1
        assert store.get_dadi_units("u1")[0]["equivalent_g"] == 28

        store.delete_recipe_data("r1")
        assert store.get_recipe("r1") is None
        assert store.get_moments("r1") == []
