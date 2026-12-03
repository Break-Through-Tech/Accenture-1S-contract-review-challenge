import re
from dataclasses import dataclass, asdict
from typing import Any, Optional


# -------------------------------------------------------------------
# Data structures
# -------------------------------------------------------------------

@dataclass(frozen=True)
class RiskRule:
    rule_id: str
    category: str
    pattern: str
    points: float
    rationale: str
    flags: int = re.IGNORECASE | re.DOTALL


@dataclass
class RuleHit:
    rule_id: str
    points: float
    rationale: str
    matched_text: str | None


@dataclass
class ClauseRiskResult:
    category: str
    evidence: str
    classification_probability: float
    substantive_score: float
    risk_level: str
    rule_hits: list[dict]
    needs_confirmation: bool


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

CATEGORY_BASE_SCORES = {
    "cap on liability": 25,
    "termination for convenience": 20,
    "governing law": 10,
    "anti-assignment": 15,
    "change of control": 20,
    "renewal term": 15,
    "exclusivity": 25,
    "non-compete": 30,
    "notice period to terminate renewal": 15,
    "liquidated damages": 25,
}


RISK_THRESHOLDS = {
    "medium": 35,
    "high": 70,
}


DEFAULT_POLICY = {
    "preferred_jurisdictions": {"new york"},
    "acceptable_jurisdictions": {
        "delaware",
        "california",
        "pennsylvania",
    },
    "high_risk_jurisdictions": set(),

    # Organization-specific thresholds
    "maximum_notice_days": 90,
    "preferred_notice_days": 30,
    "maximum_non_compete_months": 12,
    "maximum_exclusivity_months": 12,
    "maximum_liability_multiplier": 2.0,
}


# -------------------------------------------------------------------
# Text-based rules
# -------------------------------------------------------------------

RULES = [
    # cap on liability
    RiskRule(
        rule_id="LOL_NO_CAP",
        category="cap on liability",
        pattern=(
            r"\b(unlimited liability|"
            r"liability.{0,50}without (?:any )?(?:limit|limitation)|"
            r"no (?:limit|limitation).{0,40}liability)\b"
        ),
        points=50,
        rationale="The language suggests that liability may be unlimited.",
    ),
    RiskRule(
        rule_id="LOL_CAP_PRESENT",
        category="cap on liability",
        pattern=(
            r"\bliability.{0,120}"
            r"(?:shall not exceed|will not exceed|is limited to)\b"
        ),
        points=-15,
        rationale="A defined liability cap appears to be present.",
    ),
    RiskRule(
        rule_id="LOL_CONSEQUENTIAL_ALLOWED",
        category="cap on liability",
        pattern=(
            r"\b(?:liable|liability).{0,80}"
            r"(?:consequential|indirect|special|punitive) damages\b"
        ),
        points=15,
        rationale="The clause may permit consequential or indirect damages.",
    ),
    RiskRule(
        rule_id="LOL_CONSEQUENTIAL_EXCLUDED",
        category="cap on liability",
        pattern=(
            r"\b(?:neither party|in no event).{0,100}"
            r"(?:liable|liability).{0,80}"
            r"(?:consequential|indirect|special|punitive) damages\b"
        ),
        points=-10,
        rationale="The clause appears to exclude certain consequential damages.",
    ),
    RiskRule(
        rule_id="LOL_BROAD_CARVEOUTS",
        category="cap on liability",
        pattern=(
            r"\b(?:limitation|cap).{0,100}"
            r"(?:shall not apply|does not apply|will not apply).{0,100}"
            r"(?:any breach|all obligations|any claim)\b"
        ),
        points=20,
        rationale="Broad exceptions may substantially reduce the protection of the cap.",
    ),

    # termination for convenience
    RiskRule(
        rule_id="TFC_PRESENT",
        category="termination for convenience",
        pattern=r"\bterminate.{0,60}(?:for convenience|without cause)\b",
        points=10,
        rationale="A termination-for-convenience right is present.",
    ),
    RiskRule(
        rule_id="TFC_IMMEDIATE",
        category="termination for convenience",
        pattern=(
            r"\b(?:immediately|at any time).{0,60}"
            r"terminate.{0,50}(?:for convenience|without cause)\b"
        ),
        points=20,
        rationale="Termination for convenience may occur immediately or at any time.",
    ),
    RiskRule(
        rule_id="TFC_COST_RECOVERY",
        category="termination for convenience",
        pattern=(
            r"\btermination.{0,150}"
            r"(?:payment for work performed|noncancelable commitments|"
            r"costs incurred|completed work)\b"
        ),
        points=-10,
        rationale="The clause appears to provide recovery for work or committed costs.",
    ),

    # governing law
    RiskRule(
        rule_id="GOV_LAW_UNCLEAR",
        category="governing law",
        pattern=r"\bapplicable law\b",
        points=5,
        rationale="The governing jurisdiction may not be expressly identified.",
    ),
    RiskRule(
        rule_id="GOV_EXCLUSIVE_FORUM",
        category="governing law",
        pattern=r"\bexclusive (?:jurisdiction|venue)\b",
        points=5,
        rationale="The contract requires an exclusive forum.",
    ),

    # anti-assignment
    RiskRule(
        rule_id="ASSIGN_CONSENT_REQUIRED",
        category="anti-assignment",
        pattern=(
            r"\b(?:shall not|may not|cannot) assign.{0,120}"
            r"without.{0,40}(?:prior )?written consent\b"
        ),
        points=20,
        rationale="Assignment requires prior written consent.",
    ),
    RiskRule(
        rule_id="ASSIGN_SOLE_DISCRETION",
        category="anti-assignment",
        pattern=r"\bconsent.{0,60}(?:sole|absolute) discretion\b",
        points=20,
        rationale="Consent may be withheld in the other party's sole discretion.",
    ),
    RiskRule(
        rule_id="ASSIGN_REASONABLE_CONSENT",
        category="anti-assignment",
        pattern=(
            r"\b(?:not unreasonably withheld|reasonably)"
            r"(?:,? conditioned)?(?:,? or delayed)?\b"
        ),
        points=-10,
        rationale="The ability to withhold assignment consent is limited.",
    ),
    RiskRule(
        rule_id="ASSIGN_AFFILIATE_EXCEPTION",
        category="anti-assignment",
        pattern=(
            r"\bassign.{0,120}"
            r"(?:affiliate|successor|merger|reorganization)\b"
        ),
        points=-10,
        rationale="The clause appears to allow assignment in certain restructurings.",
    ),
    RiskRule(
        rule_id="ASSIGN_CHANGE_CONTROL",
        category="anti-assignment",
        pattern=r"\bchange (?:in|of) control.{0,120}assign\b",
        points=20,
        rationale="A change of control may be treated as an assignment.",
    ),

    # change of control
    RiskRule(
        rule_id="COC_TERMINATION",
        category="change of control",
        pattern=r"\bchange (?:in|of) control.{0,140}terminat(?:e|ion)\b",
        points=30,
        rationale="A change of control may give rise to a termination right.",
    ),
    RiskRule(
        rule_id="COC_CONSENT",
        category="change of control",
        pattern=(
            r"\bchange (?:in|of) control.{0,140}"
            r"(?:(?:prior written )?consent|approval)\b"
        ),
        points=25,
        rationale="A change of control may require prior consent.",
    ),
    RiskRule(
        rule_id="COC_ACCELERATION",
        category="change of control",
        pattern=(
            r"\bchange (?:in|of) control.{0,140}"
            r"(?:accelerat(?:e|ion)|immediately due|due and payable)\b"
        ),
        points=30,
        rationale="A change of control may accelerate payment obligations.",
    ),
    RiskRule(
        rule_id="COC_NOTICE_ONLY",
        category="change of control",
        pattern=(
            r"\bchange (?:in|of) control.{0,100}"
            r"(?:provide|give).{0,30}(?:written )?notice\b"
        ),
        points=-5,
        rationale="The clause appears to require notice rather than consent.",
    ),

    # renewal term
    RiskRule(
        rule_id="RENEW_AUTOMATIC",
        category="renewal term",
        pattern=r"\b(?:automatic(?:ally)? renew(?:al)?)\b",
        points=15,
        rationale="The agreement renews automatically.",
    ),
    RiskRule(
        rule_id="RENEW_SUCCESSIVE",
        category="renewal term",
        pattern=(
            r"\b(?:successive|additional).{0,30}"
            r"(?:renewal )?terms?\b"
        ),
        points=15,
        rationale="The agreement may renew for successive terms.",
    ),
    RiskRule(
        rule_id="RENEW_PRICE_CHANGE",
        category="renewal term",
        pattern=(
            r"\brenewal.{0,150}"
            r"(?:increase|adjust|change).{0,60}"
            r"(?:price|pricing|fee|fees|rate|rates)\b"
        ),
        points=15,
        rationale="Pricing may change upon renewal.",
    ),
    RiskRule(
        rule_id="RENEW_MUTUAL_AGREEMENT",
        category="renewal term",
        pattern=(
            r"\b(?:renew)?.{0,100}"
            r"(?:mutual .{0,30} agreement|agreement of both parties)\b"
        ),
        points=-15,
        rationale="Renewal appears to require affirmative mutual agreement.",
    ),

    # exclusivity
    RiskRule(
        rule_id="EXCL_PRESENT",
        category="exclusivity",
        pattern=(
            r"\b(?:exclusive(?:ly)?|"
            r"sole (?:supplier|provider|distributor|vendor)?)\b"
        ),
        points=15,
        rationale="An exclusivity obligation appears to be present.",
    ),
    RiskRule(
        rule_id="EXCL_ALTERNATIVE_RESTRICTION",
        category="exclusivity",
        pattern=(
            r"\bshall not.{0,80}"
            r"(?:purchase from|obtain from|engage|contract with).{0,80}"
            r"(?:other|another|third part)\b"
        ),
        points=20,
        rationale="The clause may restrict relationships with alternative providers.",
    ),
    RiskRule(
        rule_id="EXCL_POST_TERMINATION",
        category="exclusivity",
        pattern=(
            r"\bexclusive.{0,160}"
            r"(?:after|following|post).{0,40}terminat(?:e|ion)\b"
        ),
        points=25,
        rationale="The exclusivity restriction may continue after termination.",
    ),
    RiskRule(
        rule_id="EXCL_PERFORMANCE_CONDITION",
        category="exclusivity",
        pattern=(
            r"\bexclusive.{0,160}"
            r"(?:minimum purchase|minimum sales|performance target)\b"
        ),
        points=-10,
        rationale="exclusivity appears conditional on performance.",
    ),

    # non-compete
    RiskRule(
        rule_id="NC_PRESENT",
        category="non-compete",
        pattern=r"\b(?:non[- ]compete|shall not compete)\b",
        points=15,
        rationale="A non-compete restriction appears to be present.",
    ),
    RiskRule(
        rule_id="NC_INDEFINITE",
        category="non-compete",
        pattern=(
            r"\b(?:non[- ]compete|compete).{0,120}"
            r"(?:perpetual|indefinite|in perpetuity)\b"
        ),
        points=40,
        rationale="The non-compete restriction may be indefinite.",
    ),
    RiskRule(
        rule_id="NC_WORLDWIDE",
        category="non-compete",
        pattern=(
            r"\b(?:non[- ]compete|compete).{0,140}"
            r"(?:worldwide|anywhere in the world)\b"
        ),
        points=15,
        rationale="The restriction may have worldwide geographic scope.",
    ),
    RiskRule(
        rule_id="NC_PASSIVE_INVESTMENT_EXCEPTION",
        category="non-compete",
        pattern=(
            r"\b(?:passive investment|"
            r"less than \d+%|"
            r"not more than \d+%).{0,100}"
            r"(?:securities|stock|equity)\b"
        ),
        points=-5,
        rationale="The restriction appears to contain a passive-investment exception.",
    ),

    # notice period to terminate renewal
    RiskRule(
        rule_id="NOTICE_NARROW_WINDOW",
        category="notice period to terminate renewal",
        pattern=r"\bno earlier than.{0,100}no later than\b",
        points=20,
        rationale="Termination notice may only be given during a narrow window.",
    ),
    RiskRule(
        rule_id="NOTICE_RESTRICTIVE_METHOD",
        category="notice period to terminate renewal",
        pattern=(
            r"\bnotice.{0,120}"
            r"(?:certified mail only|registered mail only|"
            r"personal delivery only)\b"
        ),
        points=15,
        rationale="The required notice method may be unusually restrictive.",
    ),

    # liquidated damages
    RiskRule(
        rule_id="LD_PRESENT",
        category="liquidated damages",
        pattern=r"\bliquidated damage\b",
        points=10,
        rationale="The agreement contains liquidated damages.",
    ),
    RiskRule(
        rule_id="LD_CUMULATIVE",
        category="liquidated damages",
        pattern=(
            r"\bliquidated damages.{0,180}"
            r"(?:in addition to|plus|and).{0,100}"
            r"(?:other remedies|other damages|any other remedy)?\b"
        ),
        points=20,
        rationale="Liquidated damages may be cumulative with other remedies.",
    ),
    RiskRule(
        rule_id="LD_SOLE_REMEDY",
        category="liquidated damages",
        pattern=(
            r"\bliquidated damages.{0,180}"
            r"(?:sole|exclusive|only)\b"
        ),
        points=-15,
        rationale="Liquidated damages appear to be the exclusive remedy.",
    ),
    RiskRule(
        rule_id="LD_NO_LIABILITY_CAP",
        category="liquidated damages",
        pattern=(
            r"\bliquidated damages.{0,180}"
            r"(?:not subject to|excluded from|outside)?.{0,80}"
            r"(?:liability cap|limitation of liability)\b"
        ),
        points=25,
        rationale="Liquidated damages may be excluded from the liability cap.",
    ),
    RiskRule(
        rule_id="LD_CURE_PERIOD",
        category="liquidated damages",
        pattern=(
            r"\b(?:cure period|grace period|"
            r"\d+\s*days? to cure).{0,150}"
            r"liquidated damages\b"
        ),
        points=-10,
        rationale="A cure or grace period appears to apply.",
    ),
]


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def risk_level(score: float) -> str:
    if score >= RISK_THRESHOLDS["high"]:
        return "High"
    if score >= RISK_THRESHOLDS["medium"]:
        return "Medium"
    return "Low"


def add_hit(
    hits: list[RuleHit],
    rule_id: str,
    points: float,
    rationale: str,
    matched_text: str | None = None,
) -> None:
    hits.append(
        RuleHit(
            rule_id=rule_id,
            points=points,
            rationale=rationale,
            matched_text=matched_text,
        )
    )

# -------------------------------------------------------------------
# Clause scoring
# -------------------------------------------------------------------

def score_clause(
    category: str,
    evidence: str,
    probability: float,
    policy: dict[str, Any] | None = None,
    confirmation_threshold: float = 0.70,
) -> ClauseRiskResult:
    """
    Scores a single detected clause.

    The risk engine does not multiply legal risk by classifier probability.
    """
    if category not in CATEGORY_BASE_SCORES:
        raise ValueError(f"Unsupported category: {category}")

    active_policy = DEFAULT_POLICY.copy()
    if policy:
        active_policy.update(policy)

    score = CATEGORY_BASE_SCORES[category]
    hits: list[RuleHit] = []

    # Apply regex/text rules.
    for rule in RULES:
        if rule.category.casefold() != category.casefold():
            continue

        match = re.search(rule.pattern, evidence, flags=rule.flags)

        if match:
            score += rule.points
            add_hit(
                hits,
                rule_id=rule.rule_id,
                points=rule.points,
                rationale=rule.rationale,
                matched_text=match.group(0),
            )

    score = max(0.0, min(100.0, score))

    return ClauseRiskResult(
        category=category,
        evidence=evidence,
        classification_probability=probability,
        substantive_score=round(score, 1),
        risk_level=risk_level(score),
        rule_hits=[asdict(hit) for hit in hits],
        needs_confirmation=probability < confirmation_threshold,
    )

def score_chunk(
    chunk: dict,
    category_thresholds: dict[str, float] | None = None,
    default_threshold: float = 0.50,
    policy: dict | None = None,
) -> list[ClauseRiskResult]:
    """
    Scores every predicted category in one chunk.
    """
    category_thresholds = category_thresholds or {}

    evidence = chunk["text"]
    results = []

    for category, probability in zip(chunk["predicted_categories"], chunk["predicted_scores"]):
        threshold = category_thresholds.get(
            category,
            default_threshold,
        )

        # Skip categories that were not positively predicted.
        if probability < threshold:
            continue

        result = score_clause(
            category=category,
            evidence=evidence,
            probability=probability,
            policy=policy,
        )

        results.append(result)

    return [max(results, key=lambda x: x.substantive_score)] + results