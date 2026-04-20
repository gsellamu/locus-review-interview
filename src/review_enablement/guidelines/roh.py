from review_enablement.guidelines.nodes import CriteriaNodeDef

ROH_CRITERIA = (
    CriteriaNodeDef(
        code="ROH-1",
        text=(
            "Current suicidal ideation is absent, or if present is passive, "
            "without intent, plan, or available means."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-2",
        text=(
            "Current homicidal ideation is absent, or if present is passive "
            "without identified target, plan, or intent to act."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-3",
        text=(
            "No recent serious suicide attempt or self-harm episode within the "
            "past 90 days of moderate or high lethality or requiring medical care."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-4",
        text=(
            "No command hallucinations directing harm to self or others, or if "
            "present the patient demonstrates ability to resist them."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-5",
        text=(
            "No recent aggression or dangerousness toward others in the current "
            "episode or past year."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-6",
        text=(
            "Patient can meet basic self-care needs including safety, nutrition, "
            "and medication management."
        ),
        kind="criterion",
    ),
    CriteriaNodeDef(
        code="ROH-7",
        text=(
            "Judgment and impulse control are sufficient to maintain safety without "
            "intensive external structure."
        ),
        kind="criterion",
    ),
)

ROH_TREE = CriteriaNodeDef(
    code="ROH-ROOT",
    text="LOCUS Risk of Harm — all criteria met indicates baseline (low) risk.",
    kind="group",
    op="AND",
    children=ROH_CRITERIA,
)
