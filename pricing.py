from app import MODEL_PRICING, calculate_cost, count_tokens

# Lightweight wrappers and helpers for pricing logic

def get_model_pricing():
    return MODEL_PRICING


def estimate_cost_for_text(text: str, model_name: str) -> float:
    tokens = count_tokens(text, model_name)
    return calculate_cost(tokens, model_name)
