import math

from app.models import Rule


RULE_DESCRIPTIONS = {
    "R0-C": "Foto tidak mirip foto buah pada data latih; pengguna diminta mengambil foto ulang.",
    "R0-A": "Prediksi SVM dan Random Forest sepakat.",
    "R0-B": "Prediksi SVM dan Random Forest berbeda; pengguna diminta mengambil foto ulang.",
    "R1": "Keyakinan gabungan di bawah 60%; hasil tidak dapat ditentukan.",
    "R2": "Prediksi segar dengan rasio bercak gelap di bawah 10%.",
    "R3": "Prediksi segar dikoreksi menjadi kurang segar karena rasio bercak minimal 10%.",
    "R4": "Model memprediksi buah kurang segar.",
    "R5": "Model memprediksi buah busuk.",
    "R6": "Buah segar layak dikonsumsi dan disarankan disimpan di tempat sejuk.",
    "R7": "Pisang kurang segar dengan warna dominan cokelat disarankan segera diolah.",
    "R8": "Buah busuk tidak layak dikonsumsi dan harus dibuang.",
}


def _resolve_value(value, facts):
    if not isinstance(value, dict) or "operation" not in value:
        return value

    if value["operation"] == "average_plus":
        sources = value.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError("average_plus requires at least one source fact")
        average = sum(facts[source] for source in sources) / len(sources)
        return min(value["maximum"], average + value["offset"])

    raise ValueError(f"Unsupported rule conclusion operation: {value['operation']}")


def _condition_matches(condition, facts):
    if not isinstance(condition, dict):
        raise ValueError("Each rule condition must be an object")

    fact_name = condition.get("fact")
    operator = condition.get("operator")
    expected = condition.get("value")
    if fact_name not in facts:
        return False

    actual = facts[fact_name]
    if operator == "equals":
        return actual == expected
    if operator == "equals_fact":
        return expected in facts and actual == facts[expected]
    if operator == "not_equals_fact":
        return expected in facts and actual != facts[expected]
    if operator == "less_than":
        return actual < expected
    if operator == "greater_than_or_equal":
        return actual >= expected

    raise ValueError(f"Unsupported rule condition operator: {operator}")


def _rule_matches(rule, facts):
    conditions = rule.conditions
    if not isinstance(conditions, dict) or not isinstance(conditions.get("all"), list):
        raise ValueError(f"Rule {rule.code} must define an 'all' condition list")
    return all(_condition_matches(condition, facts) for condition in conditions["all"])


def run_forward_chaining(facts, rules):
    """Evaluate active rule records in priority order and return the inference result."""
    state = {
        **facts,
        "model_agreement": False,
        "combined_confidence": 0.0,
        "final_status": None,
        "requires_retake": False,
        "recommendation": None,
    }
    fired_rules = []

    for rule in sorted(rules, key=lambda item: (item.priority, item.code)):
        if not _rule_matches(rule, state):
            continue

        conclusion = rule.conclusion
        if not isinstance(conclusion, dict):
            raise ValueError(f"Rule {rule.code} conclusion must be an object")

        for key, value in conclusion.items():
            if key not in {"continue_rules", "stop"}:
                state[key] = _resolve_value(value, state)

        fired_rules.append(
            {
                "code": rule.code,
                "description": RULE_DESCRIPTIONS.get(rule.code, rule.code),
            }
        )
        if conclusion.get("stop"):
            break

    if state["final_status"] is None:
        raise ValueError("The active rules did not produce a final status")
    if state["recommendation"] is None:
        raise ValueError("The active rules did not produce a recommendation")

    return {
        "model_agreement": state["model_agreement"],
        "combined_confidence": state["combined_confidence"],
        "final_status": state["final_status"],
        "requires_retake": state["requires_retake"],
        "recommendation": state["recommendation"],
        "fired_rules": fired_rules,
    }


def evaluate_forward_chaining(
    svm_prediction,
    rf_prediction,
    dark_spot_ratio,
    fruit_slug,
    dominant_color,
    looks_like_fruit_photo=True,
):
    svm_confidence = svm_prediction.get("confidence")
    rf_confidence = rf_prediction.get("confidence")
    svm_class = svm_prediction.get("predicted_class")
    rf_class = rf_prediction.get("predicted_class")

    if svm_class not in {"segar", "kurang_segar", "busuk"}:
        raise ValueError("Unsupported SVM freshness class")
    if rf_class not in {"segar", "kurang_segar", "busuk"}:
        raise ValueError("Unsupported Random Forest freshness class")
    for name, confidence in (
        ("SVM", svm_confidence),
        ("Random Forest", rf_confidence),
    ):
        if (
            not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError(f"{name} confidence must be a number between 0 and 1")
    if (
        not isinstance(dark_spot_ratio, (int, float))
        or not math.isfinite(dark_spot_ratio)
        or not 0 <= dark_spot_ratio <= 100
    ):
        raise ValueError("dark_spot_ratio must be a number between 0 and 100")
    if not isinstance(fruit_slug, str) or not fruit_slug:
        raise ValueError("fruit_slug is required")
    if not isinstance(dominant_color, str) or not dominant_color:
        raise ValueError("dominant_color is required")
    if not isinstance(looks_like_fruit_photo, bool):
        raise ValueError("looks_like_fruit_photo must be a boolean")

    facts = {
        "svm_class": svm_class,
        "rf_class": rf_class,
        "svm_confidence": svm_confidence,
        "rf_confidence": rf_confidence,
        "selected_class": svm_class,
        "dark_spot_ratio": dark_spot_ratio,
        "fruit_slug": fruit_slug,
        "dominant_color": dominant_color,
        "looks_like_fruit_photo": looks_like_fruit_photo,
    }
    rules = Rule.query.filter_by(is_active=True).order_by(Rule.priority, Rule.code).all()
    return run_forward_chaining(facts, rules)
