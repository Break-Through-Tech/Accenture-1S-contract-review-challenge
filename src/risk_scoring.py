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
    extracted_features: dict[str, Any]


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
# Feature extraction
# -------------------------------------------------------------------

def extract_notice_days(text: str) -> int | None:
    patterns = [
        r"\bat least\s+(\d+)\s*days['’]?\s+(?:prior\s+)?(?:written\s+)?notice\b",
        r"\bnot less than\s+(\d+)\s*days['’]?\s+(?:prior\s+)?(?:written\s+)?notice\b",
        r"\b(\d+)\s*days['’]?\s+(?:prior|advance)\s+(?:written\s+)?notice\b",
        r"\bupon\s+(\d+)\s*days['’]?\s+(?:written\s+)?notice\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return int(match.group(1))

    return None


def extract_duration_months(text: str) -> int | None:
    year_match = re.search(
        r"\b(?:period|term) of\s+(\d+)\s*years?\b",
        text,
        flags=re.IGNORECASE,
    )
    if year_match:
        return int(year_match.group(1)) * 12

    month_match = re.search(
        r"\b(?:period|term) of\s+(\d+)\s*months?\b",
        text,
        flags=re.IGNORECASE,
    )
    if month_match:
        return int(month_match.group(1))

    return None


def extract_fee_multiplier(text: str) -> float | None:
    numeric_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*times.{0,60}\bfees\b",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if numeric_match:
        return float(numeric_match.group(1))

    word_multipliers = {
        "one": 1.0,
        "two": 2.0,
        "three": 3.0,
        "four": 4.0,
        "five": 5.0,
    }

    word_match = re.search(
        r"\b(one|two|three|four|five)\s*times.{0,60}\bfees\b",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if word_match:
        return word_multipliers[word_match.group(1).lower()]

    return None


def extract_jurisdiction(text: str) -> str | None:
    patterns = [
        r"\blaws? of the state of\s+([A-Za-z ]+?)(?:[,.]|\s+without|\s+excluding|$)",
        r"\blaws? of\s+([A-Za-z ]+?)(?:[,.]|\s+without|\s+excluding|$)",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            jurisdiction = re.sub(r"\s+", " ", match.group(1)).strip()
            return jurisdiction

    return None


def extract_features(
    category: str,
    evidence: str,
    supplied_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Automatically extracts simple numerical/text features, while allowing
    the caller to supply more reliable features.

    Example supplied_features:
        {
            "applies_to": "our_party",
            "duration_months": 24,
            "jurisdiction": "New York",
            "is_mutual": False,
            "has_automatic_renewal": True
        }
    """
    features: dict[str, Any] = {
        "applies_to": "unknown",
        "duration_months": None,
        "notice_days": None,
        "jurisdiction": None,
        "liability_cap_fee_multiplier": None,
        "is_mutual": None,
        "has_automatic_renewal": None,
        "continues_after_termination": None,
    }

    if category in {
        "termination for convenience",
        "notice period to terminate renewal",
    }:
        features["notice_days"] = extract_notice_days(evidence)

    if category in {
        "renewal term",
        "exclusivity",
        "non-compete",
    }:
        features["duration_months"] = extract_duration_months(evidence)

    if category == "cap on liability":
        features["liability_cap_fee_multiplier"] = extract_fee_multiplier(
            evidence
        )

    if category == "governing law":
        features["jurisdiction"] = extract_jurisdiction(evidence)

    if re.search(
        r"\b(?:each party|either party|both parties|neither party|mutual)\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        features["is_mutual"] = True

    if re.search(
        r"\b(?:automatically renew|automatic renewal)\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        features["has_automatic_renewal"] = True

    if supplied_features:
        # Human-reviewed or separately extracted values take precedence.
        features.update(supplied_features)

    return features


# -------------------------------------------------------------------
# Structured feature rules
# -------------------------------------------------------------------

def apply_feature_rules(
    category: str,
    features: dict[str, Any],
    policy: dict[str, Any],
) -> list[RuleHit]:
    hits: list[RuleHit] = []

    applies_to = features.get("applies_to", "unknown")
    is_mutual = features.get("is_mutual")

    # Directionality matters most for these categories.
    directional_categories = {
        "termination for convenience",
        "anti-assignment",
        "change of control",
        "exclusivity",
        "non-compete",
        "liquidated damages",
    }

    directional_categories = {c.casefold() for c in directional_categories}

    if category in directional_categories:
        if applies_to == "our_party":
            add_hit(
                hits,
                "APPLIES_TO_OUR_PARTY",
                15,
                "The obligation or restriction appears to apply to our party.",
            )
        elif applies_to == "counterparty":
            add_hit(
                hits,
                "APPLIES_TO_COUNTERPARTY",
                -5,
                "The obligation or restriction appears to apply primarily to the counterparty.",
            )
        elif applies_to == "mutual" or is_mutual is True:
            add_hit(
                hits,
                "MUTUAL_PROVISION",
                -5,
                "The provision appears to apply mutually.",
            )
        else:
            add_hit(
                hits,
                "DIRECTION_UNCLEAR",
                5,
                "The affected party could not be determined reliably.",
            )

    # cap on liability
    if category == "cap on liability":
        multiplier = features.get("liability_cap_fee_multiplier")

        if multiplier is not None:
            maximum = policy["maximum_liability_multiplier"]

            if multiplier > maximum:
                add_hit(
                    hits,
                    "LOL_HIGH_MULTIPLIER",
                    20,
                    (
                        f"The liability cap is {multiplier:g} times fees, "
                        f"above the policy threshold of {maximum:g}."
                    ),
                )
            elif multiplier <= 1:
                add_hit(
                    hits,
                    "LOL_LOW_MULTIPLIER",
                    -10,
                    "The liability cap is no greater than one times fees.",
                )

    # termination for convenience
    elif category == "termination for convenience":
        notice_days = features.get("notice_days")

        if notice_days is None:
            add_hit(
                hits,
                "TFC_NOTICE_UNCLEAR",
                10,
                "The termination notice period could not be determined.",
            )
        elif notice_days < 30:
            add_hit(
                hits,
                "TFC_SHORT_NOTICE",
                15,
                f"The termination notice period is only {notice_days} days.",
            )
        elif notice_days >= 30:
            add_hit(
                hits,
                "TFC_REASONABLE_NOTICE",
                -10,
                f"The clause provides {notice_days} days' notice.",
            )

    # governing law
    elif category == "governing law":
        jurisdiction = features.get("jurisdiction")

        preferred = {
            item.lower()
            for item in policy.get("preferred_jurisdictions", set())
        }
        acceptable = {
            item.lower()
            for item in policy.get("acceptable_jurisdictions", set())
        }
        high_risk = {
            item.lower()
            for item in policy.get("high_risk_jurisdictions", set())
        }

        if jurisdiction is None:
            add_hit(
                hits,
                "GOV_JURISDICTION_UNKNOWN",
                15,
                "The governing jurisdiction could not be extracted.",
            )
        else:
            normalized = jurisdiction.lower()

            if normalized in preferred:
                add_hit(
                    hits,
                    "GOV_PREFERRED",
                    -10,
                    f"{jurisdiction} is a preferred jurisdiction.",
                )
            elif normalized in high_risk:
                add_hit(
                    hits,
                    "GOV_HIGH_RISK",
                    40,
                    f"{jurisdiction} is designated as high risk by policy.",
                )
            elif normalized not in acceptable:
                add_hit(
                    hits,
                    "GOV_UNAPPROVED",
                    25,
                    f"{jurisdiction} is not on the approved jurisdiction list.",
                )

    # renewal term
    elif category == "renewal term":
        duration = features.get("duration_months")

        if duration is None:
            add_hit(
                hits,
                "RENEW_DURATION_UNCLEAR",
                10,
                "The renewal-term duration could not be determined.",
            )
        elif duration > 12:
            add_hit(
                hits,
                "RENEW_LONG_TERM",
                20,
                f"The renewal term is {duration} months.",
            )
        elif duration <= 12:
            add_hit(
                hits,
                "RENEW_SHORT_TERM",
                -5,
                f"The renewal term is {duration} months or less.",
            )

    # exclusivity
    elif category == "exclusivity":
        duration = features.get("duration_months")

        if duration is None:
            add_hit(
                hits,
                "EXCL_DURATION_UNCLEAR",
                10,
                "The duration of exclusivity could not be determined.",
            )
        elif duration > policy["maximum_exclusivity_months"]:
            add_hit(
                hits,
                "EXCL_LONG_DURATION",
                20,
                f"exclusivity lasts {duration} months.",
            )
        elif duration <= 6:
            add_hit(
                hits,
                "EXCL_SHORT_DURATION",
                -10,
                f"exclusivity lasts only {duration} months.",
            )

        if features.get("continues_after_termination") is True:
            add_hit(
                hits,
                "EXCL_CONTINUES_AFTER_TERMINATION",
                25,
                "exclusivity continues after contract termination.",
            )

    # non-compete
    elif category == "non-compete":
        duration = features.get("duration_months")

        if duration is None:
            add_hit(
                hits,
                "NC_DURATION_UNCLEAR",
                15,
                "The duration of the non-compete could not be determined.",
            )
        elif duration > policy["maximum_non_compete_months"]:
            add_hit(
                hits,
                "NC_LONG_DURATION",
                25,
                f"The non-compete lasts {duration} months.",
            )
        elif duration <= 6:
            add_hit(
                hits,
                "NC_SHORT_DURATION",
                -10,
                f"The non-compete lasts only {duration} months.",
            )

    # notice period to terminate renewal
    elif category == "notice period to terminate renewal":
        notice_days = features.get("notice_days")

        if notice_days is None:
            add_hit(
                hits,
                "NOTICE_UNCLEAR",
                20,
                "The renewal opt-out notice period could not be determined.",
            )
        elif notice_days > policy["maximum_notice_days"]:
            add_hit(
                hits,
                "NOTICE_OVER_POLICY_MAXIMUM",
                30,
                (
                    f"The notice period is {notice_days} days, above the "
                    f"{policy['maximum_notice_days']}-day policy threshold."
                ),
            )
        elif notice_days > 60:
            add_hit(
                hits,
                "NOTICE_61_TO_90",
                20,
                f"The renewal opt-out requires {notice_days} days' notice.",
            )
        elif notice_days > policy["preferred_notice_days"]:
            add_hit(
                hits,
                "NOTICE_31_TO_60",
                10,
                f"The renewal opt-out requires {notice_days} days' notice.",
            )
        else:
            add_hit(
                hits,
                "NOTICE_30_OR_LESS",
                -10,
                f"The renewal opt-out requires only {notice_days} days' notice.",
            )

    # liquidated damages
    elif category == "liquidated damages":
        if features.get("is_capped") is False:
            add_hit(
                hits,
                "LD_UNCAPPED",
                35,
                "No aggregate cap on liquidated damages was identified.",
            )
        elif features.get("is_capped") is True:
            add_hit(
                hits,
                "LD_CAPPED",
                -15,
                "Liquidated damages appear to have an aggregate cap.",
            )

        if features.get("has_cure_period") is False:
            add_hit(
                hits,
                "LD_NO_CURE_PERIOD",
                10,
                "Liquidated damages may accrue without a cure period.",
            )

    return hits


# -------------------------------------------------------------------
# Clause scoring
# -------------------------------------------------------------------

def score_clause(
    category: str,
    evidence: str,
    probability: float,
    features: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    confirmation_threshold: float = 0.70,
) -> ClauseRiskResult:
    """
    Scores a single detected clause.

    `features` can contain values generated by another extraction step.
    The risk engine does not multiply legal risk by classifier probability.
    """
    if category not in CATEGORY_BASE_SCORES:
        raise ValueError(f"Unsupported category: {category}")

    active_policy = DEFAULT_POLICY.copy()
    if policy:
        active_policy.update(policy)

    extracted_features = extract_features(
        category=category,
        evidence=evidence,
        supplied_features=features,
    )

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

    # Apply structured feature rules.
    feature_hits = apply_feature_rules(
        category=category,
        features=extracted_features,
        policy=active_policy,
    )

    for hit in feature_hits:
        score += hit.points
        hits.append(hit)

    score = max(0.0, min(100.0, score))

    return ClauseRiskResult(
        category=category,
        evidence=evidence,
        classification_probability=probability,
        substantive_score=round(score, 1),
        risk_level=risk_level(score),
        rule_hits=[asdict(hit) for hit in hits],
        needs_confirmation=probability < confirmation_threshold,
        extracted_features=extracted_features,
    )

def score_chunk(
    chunk: dict,
    category_thresholds: dict[str, float] | None = None,
    default_threshold: float = 0.50,
    policy: dict | None = None,
) -> list[ClauseRiskResult]:
    """
    Scores every predicted category in one chunk.

    Expected chunk format:
    {
        "contract_id": "...",
        "chunk_id": 12,
        "text": "...",
        "predictions": [
            {
                "category": "renewal term",
                "probability": 0.93,
                "features": {...}  # optional
            }
        ]
    }
    """
    category_thresholds = category_thresholds or {}

    evidence = chunk["text"]
    results = []

    for prediction in chunk["predictions"]:
        category = prediction["category"]
        probability = prediction["probability"]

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
            features=prediction.get("features"),
            policy=policy,
        )

        results.append(result)

    return results