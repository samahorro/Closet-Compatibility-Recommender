from itertools import combinations
from json import JSONDecoder


# ----- Pairwise Compatibility Cache ----
compatibility_cache = {}


# ----- 10.2 Cache Statistics for Instrumentation -----
cache_stats = {
    "hits": 0,
    "misses": 0
}

# ---- Defining Compatibility Model ---- (12/5/26)
COMPATIBILITY_MODE = "mock"


# ----- Temporary scoring function -----
# Called "Mocking"
def mock_compatibility(item1, item2):

    mock_scores = {
        ("B1", "T1"): 0.90,
        ("B2", "T1"): 0.75,
        ("B1", "T2"): 0.80,
        ("B2", "T2"): 0.85,

        ("S1", "T1"): 0.80,
        ("S2", "T1"): 0.65,
        ("S1", "T2"): 0.70,
        ("S2", "T2"): 0.90,

        ("B1", "S1"): 0.85,
        ("B1", "S2"): 0.60,
        ("B2", "S1"): 0.75,
        ("B2", "S2"): 0.95
    }

    pair_key = get_pair_key(item1, item2)

    return mock_scores[pair_key]



# ----- Creating a Consistent Pair Key -----
def get_pair_key(item1, item2):
    id1 = item1["item_id"]
    id2 = item2["item_id"]

    return tuple(sorted([id1, id2]))


# ---- Compatibility Cache ----
# Changing on 12/6/26 for better compatibility
def get_pair_compatibility(item1, item2):

    pair_key = get_pair_key(item1, item2)

    # Check if compatibility was previously calculated
    if pair_key in compatibility_cache:

        cache_stats["hits"] += 1

        return compatibility_cache[pair_key]

    cache_stats["misses"] += 1

    # Determining which scoring function to use
    if COMPATIBILITY_MODE == "mock":
        score = mock_compatibility(item1, item2)

    elif COMPATIBILITY_MODE == "ml":

        score = ml_compatibility(item1, item2)
    else:
        raise ValueError(
            f"Invalid compatibility mode: {COMPATIBILITY_MODE}"
        )

    # Store calculated score
    compatibility_cache[pair_key] = score

    return score

# --- 10.2.3 Reset Cache Stats ----
def reset_cache():
    compatibility_cache.clear()

    cache_stats["hits"] = 0
    cache_stats["misses"] = 0

# ---- 10.2.4 Getters for Stats -----
def get_cache_stats():

    hits = cache_stats["hits"]
    misses = cache_stats["misses"]

    total_requests = hits + misses

    if total_requests == 0:
        hit_rate = 0.0
    else:
        hit_rate = (hits / total_requests) * 100

    return {
        "hits": hits,
        "misses": misses,
        "total_requests": total_requests,
        "hit_rate": hit_rate,
        "cache_size": len(compatibility_cache)
    }


# ---- Step 5.3 Calculating outfit score -----
def calculate_outfit_score(outfit):

    if len(outfit) < 2:
        return 0.0

    total_score = 0.0
    pair_count = 0


    for item_a, item_b in combinations(outfit, 2):

        score = get_pair_compatibility(item_a, item_b)

        total_score += score
        pair_count += 1

    return total_score / pair_count

# ---- Setting Compatibility Mode ---- 12/5/26
def set_compatibility_mode(mode):

    global COMPATIBILITY_MODE

    if mode not in {"mock", "ml"}:
        raise ValueError("Compatibility mode must be in 'mock' or 'ml'")

    if COMPATIBILITY_MODE != mode:

        COMPATIBILITY_MODE = mode

        reset_cache()

# ---- Gettter function for other files to get Mode selected ----
def get_compatibility_mode():
    return COMPATIBILITY_MODE

# ---- Machine Learning Compatibility ---- 12/6/26
# Will be connected later on
def ml_compatibility(item1, item2):
    from ml.compatibility import predict_compatibility

    score = float(
        predict_compatibility(item1, item2)
    )

    if not 0.0 <= score <= 1.0:

        raise ValueError(
            f"Invalid ML compatibility score: {score}"
        )

    return score

# ---- Implementing Batch Compatibility ---- 12/6/26
def ml_compatibility_batch(pairs):
    from ml.compatibility import predict_many

    if not pairs:
        return []

    items_a = [
        item_a
        for item_a, item_b in pairs
    ]

    items_b = [
        item_b
        for item_a, item_b in pairs
    ]

    predictions = predict_many(
        items_a,
        items_b
    )

    scores = [
        float(score)
        for score in predictions
    ]

    if len(scores) != len(pairs):
        raise ValueError(
            "Incorrect number of ML predictions"
        )

    for score in scores:

        if not 0.0 <= score <= 1.0:
            raise ValueError(
                f"Invalid ML compatibility score: {score}"
            )

    return scores

# ---- Batch Cache Population --- 12/6/26
def precompute_pair_compatibilities(pairs, batch_size=256):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(
            "Batch size must be a positive integer"
        )

    missing_pairs = {}

    for item_a, item_b in pairs:

        pair_key = get_pair_key(
            item_a,
            item_b
        )

        if pair_key not in compatibility_cache:

            if pair_key not in missing_pairs:
                missing_pairs[pair_key] = (
                    item_a,
                    item_b
                )

    missing_keys = list(missing_pairs)

    for start in range(
            0, len(missing_keys), batch_size):

        batch_keys = missing_keys[
            start:start + batch_size
        ]

        batch_pairs = [
            missing_pairs[key]
            for key in batch_keys
        ]

        if COMPATIBILITY_MODE == "ml":

            scores = ml_compatibility_batch(
                batch_pairs
            )

        elif COMPATIBILITY_MODE == "mock":

            scores = [
                mock_compatibility(item_a, item_b)
                for item_a, item_b in batch_pairs
            ]

        else:

            raise ValueError(
                "Invalid compatibility mode"
            )

        for key, score in zip(batch_keys, scores):
            compatibility_cache[key] = score

    return len(missing_keys)

# ----- Generating Cross-Category Clothing Pairs ----- 12/6/26
def precompute_wardrobe_compatibilities(wardrobe, batch_size=256):
    from .wardrobe import group_by_category

    from .constraints import REQUIRED_CATEGORIES

    from itertools import combinations, product

    grouped = group_by_category(wardrobe)

    pairs = []

    for category_a, category_b in combinations(
            REQUIRED_CATEGORIES, 2):
        items_a = grouped.get(category_a, [])

        items_b = grouped.get(category_b, [])

        pairs.extend(
            product(items_a, items_b)
        )

    return precompute_pair_compatibilities(
        pairs,
        batch_size=batch_size
    )



# ---- 5.6 Testing compatibility cache -----
def test_outfit_scoring():
    from wardrobe import (
        item1,
        item2,
        item3,
        item4,
        item5,
        item6
    )

    compatibility_cache.clear()

    # Test 1: Empty outfit
    assert calculate_outfit_score([]) == 0.0

    # Test 2: Single clothing item
    assert calculate_outfit_score([item1]) == 0.0

    # Test 3: Partial outfit
    score1 = calculate_outfit_score([item1, item3])

    assert abs(score1 - 0.90) < 1e-9

    # Test 4: Complete outfit
    score2 = calculate_outfit_score(
        [item1, item3, item5]
    )

    assert abs(score2 - 0.85) < 1e-9

    # Test 5: Different complete outfit
    score3 = calculate_outfit_score(
        [item2, item4, item6]
    )

    assert abs(score3 - 0.90) < 1e-9

    # Test 6: Different item ordering
    score4 = calculate_outfit_score(
        [item5, item3, item1]
    )

    assert abs(score2 - score4) < 1e-9

    # Test 7: Verify cache reuse
    cache_size = len(compatibility_cache)

    calculate_outfit_score([item1, item3, item5])

    assert len(compatibility_cache) == cache_size

    print("All outfit scoring tests passed!")


# ---- Testing Compatibility Cache -----
def test_compatibility_cache():

    from wardrobe import item1, item3, item5

    compatibility_cache.clear()

    # Test 1: Consistent pair keys
    assert get_pair_key(item1, item3) == \
           get_pair_key(item3, item1)

    # Test 2: First compatibility request
    score1 = get_pair_compatibility(item1, item3)

    assert score1 == 0.90
    assert len(compatibility_cache) == 1

    # Test 3: Repeated compatibility request
    score2 = get_pair_compatibility(item1, item3)

    assert score1 == score2
    assert len(compatibility_cache) == 1

    # Test 4: Reversed compatibility request
    score3 = get_pair_compatibility(item3, item1)

    assert score1 == score3
    assert len(compatibility_cache) == 1

    # Test 5: New clothing pair
    score4 = get_pair_compatibility(item1, item5)

    assert score4 == 0.80
    assert len(compatibility_cache) == 2

    print("All compatibility cache tests passed!")

# Testing: Cache Statistics -----
def test_cache_statistics():
    from .wardrobe import item1, item3, item5

    reset_cache()

    # Test 1: Empty cache
    stats = get_cache_stats()

    assert stats["hits"] == 0
    assert stats["misses"] == 0
    assert stats["hit_rate"] == 0.0

    # Test 2: First compatibility request
    get_pair_compatibility(item1, item3)

    stats = get_cache_stats()

    assert stats["hits"] == 0
    assert stats["misses"] == 1

    # Test 3: Repeated compatibility request
    get_pair_compatibility(item1, item3)

    stats = get_cache_stats()

    assert stats["hits"] == 1
    assert stats["misses"] == 1

    # Test 4: Reversed pair
    get_pair_compatibility(item3, item1)

    stats = get_cache_stats()

    assert stats["hits"] == 2
    assert stats["misses"] == 1

    # Test 5: New clothing pair
    get_pair_compatibility(item1, item5)

    stats = get_cache_stats()

    assert stats["hits"] == 2
    assert stats["misses"] == 2
    assert stats["total_requests"] == 4
    assert stats["hit_rate"] == 50.0
    assert stats["cache_size"] == 2

    # Test 6: Reset cache
    reset_cache()

    stats = get_cache_stats()

    assert stats["hits"] == 0
    assert stats["misses"] == 0
    assert stats["cache_size"] == 0

    print("All cache statistics tests passed!")

def test_compatibility_modes():
    from .wardrobe import item1, item3

    set_compatibility_mode("mock")

    reset_cache()

    # Test 1: Default mock compatibility
    assert get_compatibility_mode() == "mock"

    # Test 2: Correct mock score
    score = get_pair_compatibility(item1, item3)

    assert score == 0.90

    # Test 3: Score was cached
    assert len(compatibility_cache) == 1

    # Test 4: Switch to ML mode
    set_compatibility_mode("ml")

    assert get_compatibility_mode() == "ml"

    # Test 5: Cache was cleared
    assert len(compatibility_cache) == 0

    # Test 6: Cache statistics were reset
    assert cache_stats["hits"] == 0
    assert cache_stats["misses"] == 0

    # Test 7: Switch back to mock mode
    set_compatibility_mode("mock")

    assert get_compatibility_mode() == "mock"

    # Test 8: Reject invalid mode
    try:

        set_compatibility_mode("invalid")

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid compatibility mode was accepted"
        )

    print("All compatibility mode tests passed!")


def test_ml_compatibility():
    from .dataset_loader import load_real_wardrobe
    from .wardrobe import group_by_category

    real_wardrobe = load_real_wardrobe(verbose=False)

    grouped = group_by_category(real_wardrobe)

    top = grouped["top"][0]

    bottom = grouped["bottom"][0]

    shoes = grouped["shoes"][0]

    set_compatibility_mode("ml")

    reset_cache()

    try:

        print("\n---- Real ML Compatibility Test ----")

        print(f"Top: {top['title']}")
        print(f"Bottom: {bottom['title']}")
        print(f"Shoes: {shoes['title']}")

        top_bottom = get_pair_compatibility(top, bottom)

        top_shoes = get_pair_compatibility(top, shoes)

        bottom_shoes = get_pair_compatibility(bottom, shoes)

        print("\n---- Pairwise Compatibility ----")

        print(f"Top / Bottom: {top_bottom:.4f}")
        print(f"Top / Shoes: {top_shoes:.4f}")
        print(f"Bottom / Shoes: {bottom_shoes:.4f}")

        assert 0.0 <= top_bottom <= 1.0
        assert 0.0 <= top_shoes <= 1.0
        assert 0.0 <= bottom_shoes <= 1.0

        # Verify three unique pair predictions
        assert len(compatibility_cache) == 3

        outfit = [top, bottom, shoes]

        outfit_score = calculate_outfit_score(outfit)

        expected_score = (
                                 top_bottom + top_shoes + bottom_shoes
                         ) / 3

        assert abs(outfit_score - expected_score) < 1e-8

        print("\n---- Complete Outfit ----")

        print(f"Outfit score: {outfit_score:.4f}")

        print("\n---- Cache Statistics ----")

        print(get_cache_stats())

        print("\nAll ML compatibility tests passed!")

    finally:

        set_compatibility_mode("mock")

# Testing: Batch Compatibility 12/6/26
def test_batch_compatibility():
    from .dataset_loader import load_real_wardrobe

    from .wardrobe_simulator import (
        create_simulated_wardrobe
    )

    from .wardrobe import group_by_category

    clothing_items = load_real_wardrobe(
        verbose=False
    )

    wardrobe = create_simulated_wardrobe(
        clothing_items,
        seed=42
    )

    grouped = group_by_category(wardrobe)

    top = grouped["top"][0]
    bottom = grouped["bottom"][0]
    shoes = grouped["shoes"][0]

    pairs = [
        (top, bottom),
        (top, shoes),
        (bottom, shoes)
    ]

    previous_mode = get_compatibility_mode()

    set_compatibility_mode("ml")

    reset_cache()

    try:

        # Test 1: Individual predictions
        individual_scores = [
            ml_compatibility(item_a, item_b)
            for item_a, item_b in pairs
        ]

        # Test 2: Batch predictions
        batch_scores = ml_compatibility_batch(
            pairs
        )

        assert len(batch_scores) == 3

        # Test 3: Individual and batch scores match
        for individual, batch in zip(
                individual_scores, batch_scores):
            assert abs(individual - batch) < 1e-6

        # Test 4: Empty batch
        assert ml_compatibility_batch([]) == []

        # Test 5: Precompute entire wardrobe
        reset_cache()

        computed = precompute_wardrobe_compatibilities(
            wardrobe
        )

        assert computed == 75

        assert len(compatibility_cache) == 75

        # Test 6: Cached predictions are reused
        score = get_pair_compatibility(
            top, bottom
        )

        assert abs(
            score - individual_scores[0]
        ) < 1e-6

        stats = get_cache_stats()

        assert stats["hits"] == 1
        assert stats["misses"] == 0

        # Test 7: No unnecessary recomputation
        computed_again = (
            precompute_wardrobe_compatibilities(
                wardrobe
            )
        )

        assert computed_again == 0

        # Test 8: Reversed pairs are not duplicated
        reset_cache()

        computed = precompute_pair_compatibilities([
            (top, bottom),
            (bottom, top)
        ])

        assert computed == 1

        assert len(compatibility_cache) == 1

        print("\n---- Batch Compatibility Test ----")

        print("Individual scores:", individual_scores)

        print("Batch scores:", batch_scores)

        print("\nAll batch compatibility tests passed!")

    finally:

        reset_cache()

        set_compatibility_mode(previous_mode)


def main():
    test_batch_compatibility()

if __name__ == "__main__":
   main()