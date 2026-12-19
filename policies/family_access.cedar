// Andaaz Se — Winter Recipes from Dadi
// Cedar Authorization Policies
// Enforced via embedded open-source Cedar (cedarpy) in API Gateway / Lambda layer.

// 1. Public Demo Mode: Guest users can ONLY read published demo recipes
permit(
    principal is AndaazSe::Guest,
    action == AndaazSe::Action::"ReadDemoRecipe",
    resource is AndaazSe::Recipe
)
when {
    resource.is_demo == true &&
    resource.is_published == true
};

// 2. Public Demo Mode: Guest users can run Pan-Check ONLY against demo recipes
permit(
    principal is AndaazSe::Guest,
    action == AndaazSe::Action::"RunPanCheck",
    resource is AndaazSe::Recipe
)
when {
    resource.is_demo == true &&
    resource.is_published == true
};

// 3. Authenticated family members can also read published demo recipes
permit(
    principal is AndaazSe::FamilyMember,
    action in [
        AndaazSe::Action::"ReadDemoRecipe",
        AndaazSe::Action::"RunPanCheck"
    ],
    resource is AndaazSe::Recipe
)
when {
    resource.is_demo == true &&
    resource.is_published == true
};

// 4. Authenticated family members can initiate video uploads for their own account
permit(
    principal is AndaazSe::FamilyMember,
    action == AndaazSe::Action::"UploadVideo",
    resource is AndaazSe::Recipe
)
when {
    principal.authenticated == true &&
    resource.owner_id == principal.id
};

// 5. Authenticated family owners can read their private recipes, submit HITL confirmations,
//    run Pan-Check on their recipes, and trigger Delete My Data.
permit(
    principal is AndaazSe::FamilyMember,
    action in [
        AndaazSe::Action::"ReadPrivateRecipe",
        AndaazSe::Action::"SubmitHitlConfirmation",
        AndaazSe::Action::"RunPanCheck",
        AndaazSe::Action::"OrganizeRecipe",
        AndaazSe::Action::"DeleteMyData"
    ],
    resource is AndaazSe::Recipe
)
when {
    principal.authenticated == true &&
    resource.owner_id == principal.id
};

// 6. Only the authenticated family owner can view raw video assets, keyframes, or clips
permit(
    principal is AndaazSe::FamilyMember,
    action == AndaazSe::Action::"ViewRawVideo",
    resource is AndaazSe::VideoAsset
)
when {
    principal.authenticated == true &&
    resource.owner_id == principal.id
};

// 7. Only the authenticated family owner can manage their DadiUnits calibration profile
permit(
    principal is AndaazSe::FamilyMember,
    action == AndaazSe::Action::"ManageDadiUnits",
    resource is AndaazSe::DadiUnits
)
when {
    principal.authenticated == true &&
    resource.owner_id == principal.id
};

// 8. Defense-in-depth: Guests are explicitly forbidden from all private/mutating actions
forbid(
    principal is AndaazSe::Guest,
    action in [
        AndaazSe::Action::"ReadPrivateRecipe",
        AndaazSe::Action::"ViewRawVideo",
        AndaazSe::Action::"UploadVideo",
        AndaazSe::Action::"SubmitHitlConfirmation",
        AndaazSe::Action::"ManageDadiUnits",
        AndaazSe::Action::"OrganizeRecipe",
        AndaazSe::Action::"DeleteMyData"
    ],
    resource
);
