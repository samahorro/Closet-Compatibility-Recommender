"""Starter Streamlit app (no model wired yet)."""
import streamlit as st
from rembg import remove
from PIL import Image
from io import BytesIO
from app.photo_features import featurize_photo
from ml.compatibility import predict_compatibility

# Configure the application title and navigation
st.set_page_config(page_title="Closet Compatibility Recommender", page_icon="👕")
st.title("Closet Compatibility Recommender")
st.caption("AI outfit recommendations using items you already own")
mode = st.sidebar.radio("Mode", ["My Closet", "Should I Buy This?"])
@st.cache_resource
def load_bg_remover():
    from rembg import new_session
    return new_session("u2net")


# Remove the background from an uploaded clothing image
def remove_bg(image_bytes):
    session = load_bg_remover()
    processed_bytes = remove(image_bytes, session=session)

    return Image.open(BytesIO(processed_bytes)).convert("RGBA")


# __________________________________________________Temporary Code________________________________________________________
if mode == "My Closet":
    # st.info("Coming next: Upload your items and build compatible outfits.")
    
    # Initialize a temporary wardrobe that continues across Stremlit reruns
    if "closet" not in st.session_state:
        st.session_state.closet = []
    st.header("My Closet")
    st.write("Upload a photo of a clothing item you own")

    # User upload clothing image
    user_uploaded_file = st.file_uploader("Choose a clothing image", type=["jpg", "jpeg", "png"])

    # Display preview of user's uploaded image
    if user_uploaded_file is not None:
        st.image(user_uploaded_file, caption="Uploaded clothing item", width=300)


        # Process the uploaded photo and store the transparent PNG
        if st.button("Remove Background"):
            with st.spinner("Removing background. Please wait"):
                processed_image = remove_bg(user_uploaded_file.getvalue())
                #st.session_state.processed_image = processed_image
                buffer = BytesIO()
                processed_image.save(buffer, format ="PNG")
                st.session_state.processed_image = buffer.getvalue()
                st.session_state.processed_file_id = (user_uploaded_file.file_id)

        if ("processed_image" in st.session_state and st.session_state.get("processed_file_id") == user_uploaded_file.file_id):
            st.image(st.session_state.processed_image, caption="Background successfully removed!", width=300)
        
        # Add dropdown menu with selections Top, Bottom, Shoes, Outerwear, and Accessory (for now)
        category = st.selectbox("Select a clothing category", ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"])

        # let user describe the clothing item for TF-IDF extraction
        clothing_description = st.text_input(
            "Clothing Description", placeholder= "Example: Blue denim jacket"
        )
        st.write(f"Selected category: {category}")

        if st.button("Add to Closet"):
            
            if not clothing_description.strip():
                st.warning("Please enter a clothing description")
            else:
                saved_image =(
                    st.session_state.processed_image
                    if st.session_state.get("processed_file_id") == user_uploaded_file.file_id
                    else user_uploaded_file.getvalue()
                )

                original_image = Image.open(
                    BytesIO(user_uploaded_file.getvalue())
                ).convert("RGB")

                # Generate ML features using ResNet-50 and TF-IDF
                with st.spinner("Getting clothing features"):
                    ml_features = featurize_photo(
                        original_image,
                        clothing_description
                    )

                # Save clothing item and its ML features
                clothing_item = {
                    "name": user_uploaded_file.name,
                    "category": category,
                    "description": clothing_description,
                    "image": saved_image,
                    "features": ml_features
                }

                st.session_state.closet.append(clothing_item)
                st.success("Clothing item added to your closet!")
        
    st.subheader("Your Wardrobe")
    if len(st.session_state.closet) == 0:
        st.info("Your closet is empty!")
    else:
        columns = st.columns(3)

        for index, item in enumerate(st.session_state.closet):
            with columns[index % 3]:
                st.image(item["image"], width= "stretch")
                st.write(item["name"])
                st.caption(item["category"])

                if st.button("Remove", key=f"remove_{index}"):
                    st.session_state.closet.pop(index)
                    st.rerun()
    st.subheader("Check For Clothing Compatibility")

    # Only use clothing items that have ML features
    ready_items = [
        (index, item)
        for index, item in enumerate(st.session_state.closet)
        if "features" in item
    ]

    if len(ready_items) < 2:
        st.info("Add at least two clothing items with description to compare them")
    else:
        # Create readable names for the dropdown menus
        item_options = {
            f"{index+1}. {item['name']} ({item['category']})": index
            for index, item in ready_items
        }

        first_item = st.selectbox(
            "Select the first clothing item",
            options = list(item_options.keys()),
            key = "compact_first"
        )

        second_item = st.selectbox(
            "Select the second clothing item",
            options = list(item_options.keys()),
            index=1,
            key = "compact_second"
        )

        if st.button("Check Compatibility!"):
            first_index = item_options[first_item]
            second_index = item_options[second_item]
            if first_index == second_index:
                st.warning("Please pick two different clothing items.")
            else:
                item_a = st.session_state.closet[first_index]
                item_b = st.session_state.closet[second_index]

                # compatibility model in use
                with st.spinner("Calculating compatibility"):
                    score = predict_compatibility(
                        item_a["features"],
                        item_b["features"]
                    )
                st.metric(
                    "Predicted Compatibility",
                    f"{score * 100:.2f}%"
                )
    st.subheader("Your Wardrobe")
    st.subheader("Check For Clothing Compatibility")
    st.subheader("Build an outfit")

    if len(st.session_state.closet) == 0:
        st.info("Add clothing items to your closet to build an outfit")
    else:
        # create a list of clothing items for the dropdown
        outfit_options = {
            f"{index + 1}. {item['name']} ({item['category']})": index
            for index, item in enumerate(st.session_state.closet)
        }

        selected_name = st.selectbox(
            "Choose an item to build an outfit around",
            options = list(outfit_options.keys()),
            key="outfit_selected"
        )

        selected_index = outfit_options[selected_name]
        selected_item = st.session_state.closet[selected_index]

        # Preview the selected clothing item
        st.image(
            selected_item["image"],
            caption=selected_item["category"],
            width=250
        )

        if st.button("Generate Outfits"):
            st.info(
                "Outfit-search algorithm yet to be integrated"
            )
# ________________________________________________________________________________________________________________________

else:
    #st.info("Coming next: Add a shopping item to estimate versatility and cost per outfit.")
    st.header("Should I Buy This?")
    st.write("Upload a photo of a clothing item you're thinking about buying.")

    shopping_item = st.file_uploader(
        "Pick a clocthing image", type=["jpg", "jpeg", "png"], key = "shopping_upload"
    )

    if shopping_item is not None:
        st.image(
            shopping_item, caption="Potential purchase", width=300
        )

        shopping_label = st.selectbox("Select a category", 
                                      ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"],
                                      key = "shopping_category"
                                      )

        shopping_description = st.text_input(
            "Clothing Description", 
            placeholder="Example: Black denim jeans",
            key="shopping_description"
        )
        
        clothing_price = st.number_input(
            "Price of the item ($)",
            min_value=0.0,
            value= None,
            step = 1.0,
            placeholder="Enter the price (optional)",
            key="clothing_price"
        )

        shopping_item_bytes = shopping_item.getvalue()
        if st.button("Remove Shopping Background"):
            with st.spinner("Removing background. Please wait..."):
                processed_shopping = remove_bg(shopping_item_bytes)
                buffer = BytesIO()
                processed_shopping.save(buffer, format="PNG")
                st.session_state.shopping_processed_image = buffer.getvalue()
                st.session_state.shopping_original_bytes = shopping_item_bytes
        if("shopping_processed_image" in st.session_state and st.session_state.get("shopping_original_bytes") == shopping_item_bytes):
            st.image(
                st.session_state.shopping_processed_image, caption="Shopping background removed",
                width = 300
            )
    if st.button("Evaluate Item", key="evaluate_shopping"):
        if shopping_item is None:
            st.warning("Upload an image first.")
        elif not shopping_description.strip():
            st.warning("Enter a clothing description.")
        elif len(st.session_state.get("closet", [])) == 0:
            st.warning("Add clothing to your closet first!")
        else:
            st.subheader("Purchase Evaluation")
            st.success("Closet ready for evaluation!")
            shopping_image = Image.open(
                BytesIO(shopping_item.getvalue())
            ).convert("RGB")

            with st.spinner("Analyzing the shopping item. Please wait..."):
                shopping_features = featurize_photo(
                    shopping_image,
                    shopping_description
                )
            st.success("Shopping item features extracted successfully!")
            compatibility_results = []

            for item in st.session_state.closet:
                if "features" not in item:
                    continue
                score = predict_compatibility(
                    shopping_features,
                    item["features"]
                )

                compatibility_results.append({
                    "item": item,
                    "score": score
                })
            compatibility_results.sort(
                key = lambda result: result["score"],
                reverse = True
            )
            shopping_features = featurize_photo(
                shopping_image, shopping_description
            )

            st.write("Versatility Score")
            st.info("PLACE HOLDER")

            st.write("Best Matching Items")
            if len(compatibility_results) == 0:
                st.info("No Clothing items available for comparioson.")
            else:
                columns = st.columns(3)
                for index, result in enumerate(compatibility_results):
                    item = result["item"]
                    score = result["score"]

                    with columns[index % 3]:
                        st.image(item["image"], width = "stretch")
                        st.write(item["description"])
                        st.caption(item["category"])
                        st.metric(
                            "Predicted Compatibility",
                            f"{score * 100:.2f}%"
                        )

            st.write("Similar clothing items already owned")
            st.info("PLACE HOLDER")

            if clothing_price is not None:
                st.write("Cost Per Outfit")
                st.info("PLACE HOLDER")