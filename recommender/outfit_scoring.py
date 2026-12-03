from itertools import combinations
from json import JSONDecoder

# ----- Pairwise Compatibility Cache ----
compatibility_cache = {}

# ----- 10.2 Cache Statistics for Instrumentation -----
cache_stats = {
    "hits": 0,
    "misses": 0
}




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

def get_pair_compatibility(item1, item2):
    pair_key = get_pair_key(item1, item2)

    if pair_key in compatibility_cache:

        # --- 10.2.2 ---
        cache_stats["hits"] += 1

        return compatibility_cache[pair_key]

    # --- 10.2.2 ----
    cache_stats["misses"] += 1

    score = mock_compatibility(item1, item2)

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
    from wardrobe import item1, item3, item5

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







def main():
    test_cache_statistics()

if __name__ == "__main__":
    main()