import json
import numpy as np

from pathlib import Path

from .constraints import REQUIRED_CATEGORIES

from .wardrobe import (
    group_by_category,
    display_outfit
)




PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "valid_cleaned.json"
)

FEATURES_PATH = (
    PROJECT_ROOT / "data" / "features.npz"
)

CATEGORY_MAP = {
    "tops": "top",
    "bottoms": "bottom",
    "shoes": "shoes"
}

# ---- Loading Function -----
def load_clothing_metadata(dataset_path=DATASET_PATH):

    with open(dataset_path, "r", encoding="utf-8") as file:

        outfits = json.load(file)

    clothing_items = {}

    for outfit in outfits:

        for item in outfit["items"]:

            item_id = str(item["item_id"])

            original_category = item["category"]

            # Skipping categories that our algorithm does not currently support
            if original_category not in CATEGORY_MAP:
                continue

            # Prevent Duplicate clothing items.
            if item_id in clothing_items:
                continue

            clothing_items[item_id] = {
                "item_id": item_id,
                "title": item["title"],
                "category": CATEGORY_MAP[original_category],
                "original_category": original_category,
                "category_id": item["category_id"]
            }

    return list(clothing_items.values())


# ---- Inspecting Feature File ----- (12/4/26)
def inspect_features(features_path=FEATURES_PATH):
    with np.load(features_path, allow_pickle=False) as features:

        print("\n---- Feature Dataset ----")

        print("Available arrays:", features.files)

        for key in features.files:

            array = features[key]

            print(f"\nArray name: {key}")
            print(f"Shape: {array.shape}")
            print(f"Dimensions: {array.ndim}")
            print(f"Data type: {array.dtype}")

# ----- Load Features func ----- (12/4/26)
def load_features(features_path=FEATURES_PATH):

    with np.load(features_path, allow_pickle=False) as features:

        item_ids = features["item_ids"]
        image_features = features["image"]
        text_features = features["text"]

    # Verifying item ID dimensions
    if item_ids.ndim != 1:
        raise ValueError("Item IDs must 1-dimensional")

    # Verifying image feature dimensions
    if image_features.shape != (len(item_ids), 2048):
        raise ValueError("Invalid image feature dimensions")

    # Verifying text feature dimensions
    if text_features.shape != (len(item_ids), 256):
        raise ValueError("Invalid text feature dimensions")


    feature_lookup = {}

    for index, item_id in enumerate(item_ids):

        item_id = str(item_id)

        if item_id in feature_lookup:
            raise ValueError(f"Duplicate feature ID: {item_id}")

        feature_lookup[item_id] = {
            "image": image_features[index],
            "text": text_features[index],
        }

    return feature_lookup

# ---- Combining Metadata Features ----
def combine_metadata_features(clothing_items, feature_lookup):

    combined_items = []
    missing_items = []

    for item in clothing_items:

        item_id = item["item_id"]

        # Checking if features exist for clothing item
        if item_id not in feature_lookup:

            missing_items.append(item_id)
            continue

        # Preserving original metadata
        combined_item = item.copy()

        # Connecting Image and Txt feature vectors
        combined_item["image"] = feature_lookup[item_id]["image"]
        combined_item["text"] = feature_lookup[item_id]["text"]


        combined_items.append(combined_item)


    return combined_items, missing_items


def load_real_wardrobe(dataset_path=DATASET_PATH, features_path=FEATURES_PATH, verbose=True):

    clothing_items = load_clothing_metadata(dataset_path)

    feature_lookup = load_features(features_path)

    combined_items, missing_items = combine_metadata_features(clothing_items, feature_lookup)

    if verbose:

        print("\n----- Dataset Integration -----")

        print(f"Metadata items: {len(clothing_items)}")

        print(f"Available feature IDs: {len(feature_lookup)}")

        print(f"Successfully matched: {len(combined_items)}")

        print(f"Missing items: {len(missing_items)}")

        if len(clothing_items) > 0:

            match_rate = (len(combined_items) / len(clothing_items)) * 100

            print(f"Match rate: {match_rate:.2f}%")

    return combined_items


# ----- Testing dataset if it loads ----
def test_dataset_loader():

    items = load_clothing_metadata()

    # Test 1: Dataset is not empty
    assert len(items) > 0

    # Test 2: Correct number of supported items
    assert len(items) == 6173

    # Test 3: No duplicate item IDs
    item_ids = {
        item["item_id"]
        for item in items
    }

    assert len(item_ids) == len(items)

    # Test 4: Supported categories only
    for item in items:
        assert item["category"] in {
            "top",
            "bottom",
            "shoes"
        }

    # Test 5: Correct category counts
    grouped = group_by_category(items)

    assert len(grouped["top"]) == 1797

    assert len(grouped["bottom"]) == 1640

    assert len(grouped["shoes"]) == 2736

    print("All dataset loader tests passed!")

# Testing: Real Wardrobe run
def test_real_wardrobe(real_wardrobe):

    # Test 1: Wardrobe is not empty
    assert len(real_wardrobe) > 0

    # Test 2: No duplicate clothing IDs
    item_ids = {
        item["item_id"]
        for item in real_wardrobe
    }

    assert len(item_ids) == len(real_wardrobe)

    required_keys = {
        "item_id",
        "title",
        "category",
        "image",
        "text"
    }

    for item in real_wardrobe:
        # Test 3: Required dictionary keys
        assert required_keys.issubset(item.keys())

        # Test 4: Valid clothing categories
        assert item["category"] in REQUIRED_CATEGORIES

        # Test 5: Correct image feature dimensions
        assert item["image"].shape == (2048,)

        # Test 6: Correct text feature dimensions
        assert item["text"].shape == (256,)

        # Test 7: Correct image data type
        assert item["image"].dtype == np.float32

        # Test 8: Correct text data type
        assert item["text"].dtype == np.float32

        # Test 9: Valid numerical feature values
        assert np.isfinite(item["image"]).all()
        assert np.isfinite(item["text"]).all()

    # Test 10: All required categories are available
    grouped = group_by_category(real_wardrobe)

    for category in REQUIRED_CATEGORIES:
        assert len(grouped.get(category, [])) > 0

    print("All real wardrobe tests passed!")




def main():
    test_dataset_loader()

    real_wardrobe = load_real_wardrobe()

    test_real_wardrobe(real_wardrobe)

    grouped = group_by_category(real_wardrobe)

    print("\n---- Combined Clothing Dataset ----")

    print(f"Total clothing items: {len(real_wardrobe)}")

    for category in REQUIRED_CATEGORIES:
        print(
            f"{category}: "
            f"{len(grouped.get(category, []))} clothing items"
        )

    print("\n---- Sample Clothing Item ----")

    sample_item = real_wardrobe[0]

    print(f"Item ID: {sample_item['item_id']}")
    print(f"Title: {sample_item['title']}")
    print(f"Category: {sample_item['category']}")

    print(f"Image shape: {sample_item['image'].shape}")
    print(f"Text shape: {sample_item['text'].shape}")

    print("\nFirst 5 image feature values:")
    print(sample_item["image"][:5])

    print("\nFirst 5 text feature values:")
    print(sample_item["text"][:5])


if __name__ == "__main__":
    main()



