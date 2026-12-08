from itertools import product
from threading import RLock
from .constraints import REQUIRED_CATEGORIES
from .wardrobe import group_by_category
from .outfit_search import recommend_outfits
from .versatility import compare_candidates
from .outfit_scoring import (
    set_compatibility_mode,
    get_compatibility_mode,
    reset_cache,
    get_cache_stats,
    precompute_wardrobe_compatibilities,
    precompute_pair_compatibilities
)

DEFAULT_BEAM_WIDTH = 50

DEFAULT_TOP_K = 3

DEFAULT_THRESHOLD = 0.50

DEFAULT_BATCH_SIZE = 256

_service_lock = RLock()

# ---- Clothing Validation ----- 12/6/26
def validate_clothing_item(item):

    required_keys = {
        "item_id",
        "title",
        "category",
        "image",
        "text"
    }

    missing_keys = required_keys - item.keys()

    if missing_keys:
        raise ValueError(
            f"Missing clothing attributes: {missing_keys}"
        )

    if item["category"] not in REQUIRED_CATEGORIES:
        raise ValueError(
            f"Unsupported category: {item['category']}"
        )

    if item["image"].shape != (2048,):
        raise ValueError(
            "Invalid image feature dimensions"
        )

    if item["text"].shape != (256,):
        raise ValueError(
            "Invalid text feature dimensions"
        )


# ---- Wardrobe Validation ---- 12/6/26
# Prevents duplicate ID's from interfering

def validate_wardrobe(wardrobe):

    seen_ids = set()

    for item in wardrobe:

        validate_clothing_item(item)

        item_id = item["item_id"]

        if item_id in seen_ids:

            raise ValueError(
                f"Duplicate clothing ID: {item_id}"
            )

        seen_ids.add(item_id)


# ---- Fomatting Results for the frontend ---- 12/6/26
def format_clothing_item(item):

    return {
        "item_id": str(item["item_id"]),
        "title": item["title"],
        "category": item["category"]
    }


def format_outfit_result(result):

    return {
        "outfit": [
            format_clothing_item(item)
            for item in result["outfit"]
        ],

        "score": float(result["score"])
    }

# ----- Outfit Recommendation Service ---- 12/6/26
def generate_recommendations(
        wardrobe,
        top_k=DEFAULT_TOP_K,
        beam_width=DEFAULT_BEAM_WIDTH,
        method="beam",
        use_batch=True):

    validate_wardrobe(wardrobe)

    with _service_lock:

        previous_mode = get_compatibility_mode()

        set_compatibility_mode("ml")

        reset_cache()

        try:

            precomputed_pairs = 0

            if use_batch:

                precomputed_pairs = (
                    precompute_wardrobe_compatibilities(
                        wardrobe,
                        batch_size=DEFAULT_BATCH_SIZE
                    )
                )

            results = recommend_outfits(
                wardrobe,
                top_k=top_k,
                beam_width=beam_width,
                method=method
            )

            return {
                "wardrobe_size": len(wardrobe),
                "method": method,
                "beam_width": (
                    max(beam_width, top_k)
                    if method == "beam"
                    else None
                ),
                "recommendation_count": len(results),
                "precomputed_pairs": precomputed_pairs,
                "recommendations": [
                    format_outfit_result(result)
                    for result in results
                ],
                "cache_stats": get_cache_stats()
            }

        finally:

            reset_cache()

            set_compatibility_mode(previous_mode)

# ---- Batch Precomputation for Potential Purchases ----- 12/6/26
# Leveraging Batch predictions when evaluating versatility
def precompute_candidate_compatibilities(wardrobe, candidate_items):
    grouped = group_by_category(wardrobe)

    pairs = []

    for candidate in candidate_items:

        remaining_categories = [
            category
            for category in REQUIRED_CATEGORIES
            if category != candidate["category"]
        ]

        category_a, category_b = remaining_categories

        items_a = grouped.get(category_a, [])

        items_b = grouped.get(category_b, [])

        if not items_a or not items_b:
            continue

        pairs.extend(
            (candidate, item)
            for item in items_a
        )

        pairs.extend(
            (candidate, item)
            for item in items_b
        )

        pairs.extend(
            product(items_a, items_b)
        )

    return precompute_pair_compatibilities(
        pairs,
        batch_size=DEFAULT_BATCH_SIZE
    )


# ---- Formatting Versatility Results ---- 12/6/26
def format_versatility_result(result, top_k=3):

    return {
        "candidate_item": format_clothing_item(
            result["candidate_item"]
        ),

        "threshold": result["threshold"],

        "total_outfits": result["total_outfits"],

        "compatible_count": result["compatible_count"],

        "versatility_score": result["versatility_score"],

        "average_score": result["average_score"],

        "best_score": result["best_score"],

        "best_outfits": [
            format_outfit_result(outfit)
            for outfit in result["all_outfits"][:top_k]
        ],

        "compatible_outfits": [
            format_outfit_result(outfit)
            for outfit in result["compatible_outfits"][:top_k]
        ]
    }

# ---- Purchase Evaluation Service ---- 12/6/26
def evaluate_potential_purchases(
        wardrobe,
        candidate_items,
        threshold=DEFAULT_THRESHOLD,
        top_k=DEFAULT_TOP_K,
        use_batch=True):

    validate_wardrobe(wardrobe)

    validate_wardrobe(candidate_items)

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Threshold must be between 0 and 1"
        )

    if type(top_k) is not int or top_k < 1:

        raise ValueError(
            "Top-K must be a positive integer"
        )

    wardrobe_ids = {
        item["item_id"]
        for item in wardrobe
    }

    for candidate in candidate_items:

        if candidate["item_id"] in wardrobe_ids:

            raise ValueError(
                "Candidate item already exists in wardrobe"
            )

    with _service_lock:

        previous_mode = get_compatibility_mode()

        set_compatibility_mode("ml")

        reset_cache()

        try:

            precomputed_pairs = 0

            if use_batch:

                precomputed_pairs = (
                    precompute_candidate_compatibilities(
                        wardrobe,
                        candidate_items
                    )
                )

            results = compare_candidates(
                wardrobe,
                candidate_items,
                threshold=threshold
            )

            return {
                "wardrobe_size": len(wardrobe),
                "candidate_count": len(candidate_items),
                "threshold": threshold,
                "precomputed_pairs": precomputed_pairs,

                "rankings": [
                    format_versatility_result(
                        result,
                        top_k=top_k
                    )
                    for result in results
                ],

                "cache_stats": get_cache_stats()
            }

        finally:

            reset_cache()

            set_compatibility_mode(previous_mode)


# Testing: Recommendation Service 12/6/26
def test_recommendation_service(wardrobe, candidate_items):
    import json

    recommendations = generate_recommendations(
        wardrobe,
        top_k=3
    )

    # Test 1: Correct number of recommendations
    assert recommendations["recommendation_count"] == 3

    # Test 2: Correct default beam width
    assert recommendations["beam_width"] == 50

    # Test 3: Valid complete outfits
    for result in recommendations["recommendations"]:
        outfit = result["outfit"]

        assert len(outfit) == 3

        categories = {
            item["category"]
            for item in outfit
        }

        assert categories == set(REQUIRED_CATEGORIES)

    # Test 4: Valid compatibility scores
    for result in recommendations["recommendations"]:
        assert 0.0 <= result["score"] <= 1.0

    # Test 5: Recommendations are sorted
    scores = [
        result["score"]
        for result in recommendations["recommendations"]
    ]

    assert scores == sorted(scores, reverse=True)

    # Test 6: JSON serialization
    json.dumps(recommendations)

    purchases = evaluate_potential_purchases(
        wardrobe,
        candidate_items,
        threshold=0.50
    )

    # Test 7: All candidates evaluated
    assert purchases["candidate_count"] == len(
        candidate_items
    )

    assert len(purchases["rankings"]) == len(
        candidate_items
    )

    # Test 8: Valid versatility percentages
    for result in purchases["rankings"]:
        assert 0.0 <= result["versatility_score"] <= 100.0

        assert (
                result["compatible_count"]
                <= result["total_outfits"]
        )

    # Test 9: Correct candidate ranking
    rankings = [
        (
            result["versatility_score"],
            result["average_score"],
            result["best_score"]
        )
        for result in purchases["rankings"]
    ]

    assert rankings == sorted(
        rankings,
        reverse=True
    )

    # Test 10: Purchase results are serializable
    json.dumps(purchases)

    print("\nAll recommendation service tests passed!")

def main():
    import json

    from .dataset_loader import load_real_wardrobe

    from .wardrobe_simulator import (
        create_simulated_wardrobe
    )

    clothing_items = load_real_wardrobe(
        verbose=False
    )

    wardrobe = create_simulated_wardrobe(
        clothing_items,
        tops=5,
        bottoms=5,
        shoes=5,
        seed=42
    )

    wardrobe_ids = {
        item["item_id"]
        for item in wardrobe
    }

    candidate_items = [
        item
        for item in clothing_items
        if item["category"] == "top"
           and item["item_id"] not in wardrobe_ids
    ][:3]

    test_recommendation_service(
        wardrobe,
        candidate_items
    )

    recommendations = generate_recommendations(
        wardrobe
    )

    print("\n---- Frontend Recommendation Output ----")

    print(
        json.dumps(
            recommendations,
            indent=4
        )
    )

    purchases = evaluate_potential_purchases(
        wardrobe,
        candidate_items
    )

    print("\n---- Frontend Purchase Evaluation Output ----")

    print(
        json.dumps(
            purchases,
            indent=4
        )
    )


if __name__ == "__main__":
    main()

