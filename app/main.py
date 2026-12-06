# ----------Imports and Application Setup----------
import streamlit as st
from rembg import remove
from PIL import Image
from io import BytesIO
from app.photo_features import featurize_photo
from ml.compatibility import predict_compatibility

# ----------Streamlit Page Configuration----------
st.set_page_config(page_title="Closet Compatibility Recommender", page_icon="👕")
st.title("Closet Compatibility Recommender")
st.caption("AI outfit recommendations using items you already own")
mode = st.sidebar.radio("Mode", ["My Closet", "Should I Buy This?"])

# ----------Background Removal----------
@st.cache_resource
def load_bg_remover():
    from rembg import new_session
    # Create a background-removal session using U2-Net 
    return new_session("u2net")

def remove_bg(image_bytes):

    # Reuse the cached background-removal model
    session = load_bg_remover()

    # Process the uploaded image to remove its background
    processed_bytes = remove(image_bytes, session=session)

    # Convert the processed image bytes into a PIL image
    # RGBA preserves transparency using an alpha channel
    return Image.open(BytesIO(processed_bytes)).convert("RGBA")

# ----------My Closet----------
if mode == "My Closet":
    # Initialize user's wardrobe as empty
    # Streamlit session_state preserves the list across reruns,
    # but the items are not permanently saved to a database
    # Session state keeps wardrobe items available between reruns, not permanetly
    if "closet" not in st.session_state:
        st.session_state.closet = []
    
    st.header("My Closet")
    st.write("Upload a photo of a clothing item you own")

    # ----------Clothing upload and background removal----------
    user_uploaded_file = st.file_uploader("Choose a clothing image", type=["jpg", "jpeg", "png"])
    if user_uploaded_file is not None:
        st.image(user_uploaded_file, caption="Uploaded clothing item", width=300)
        if st.button("Remove Background"):
            with st.spinner("Removing background. Please wait"):

                # Send the uploaded image bytes to the U2-Net model
                processed_image = remove_bg(user_uploaded_file.getvalue())
                
                # Store the processed image as PNG bytes in memory
                # since PNG supports transparent backgrounds
                buffer = BytesIO()
                processed_image.save(buffer, format ="PNG")
                
                # Save the processed image for future Streamlit runs
                st.session_state.processed_image = buffer.getvalue()
                st.session_state.processed_file_id = (user_uploaded_file.file_id)
        
        # Display the background-removed image only when it belongs
        # to the currently uploaded clothing photograph
        if ("processed_image" in st.session_state and st.session_state.get("processed_file_id") == user_uploaded_file.file_id):
            st.image(st.session_state.processed_image, caption="Background successfully removed!", width=300)
        
        # ----------Clothing Details----------
        category = st.selectbox("Select a clothing category", ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"])
        clothing_description = st.text_input(
            "Clothing Description", placeholder= "Example: Blue denim jacket"
        )
        st.write(f"Selected category: {category}")

        # ----------Save Clothing and Extract ML Features----------
        if st.button("Add to Closet"):
            if not clothing_description.strip():
                st.warning("Please enter a clothing description")
            else:
                # Use the background-removed image if available
                # Otherwise, save the original uploaded image 
                saved_image =(
                    st.session_state.processed_image
                    if st.session_state.get("processed_file_id") == user_uploaded_file.file_id
                    else user_uploaded_file.getvalue()
                )

                # Open the original photo and convert ot ro RGB
                # This prepares the image for ResNet-50 feature extraction
                original_image = Image.open(
                    BytesIO(user_uploaded_file.getvalue())
                ).convert("RGB")

                # Extract numerical features from the clothing photo
                # using ResNet-50 and its description using TF-IDF
                with st.spinner("Getting clothing features"):
                    ml_features = featurize_photo(
                        original_image,
                        clothing_description
                    )

                # Store the clothing item's information in a dictionary 
                # The features will be used for compatibility predictions
                clothing_item = {
                    "name": user_uploaded_file.name,
                    "category": category,
                    "description": clothing_description,
                    "image": saved_image,
                    "features": ml_features
                }

                # Save the item in the temporary wardrobe
                # Session state keeps it available across Streamlit reruns
                st.session_state.closet.append(clothing_item)

                # Confirm that the clothing item was added successfully
                st.success("Clothing item added to your closet!")

    # ----------Wardrobe Gallery---------- 
    # Display all clothing items currently saved in the user's wardrobe   
    st.subheader("Your Wardrobe")
    if len(st.session_state.closet) == 0:
        st.info("Your closet is empty!")
    else:

        # Arrange clothing items in a three-column layout
        columns = st.columns(3)

        # Loop through each clothing item stored in the wardrobe
        for index, item in enumerate(st.session_state.closet):
            with columns[index % 3]:
                st.image(item["image"], width= "stretch")
                st.write(item["name"])
                st.caption(item["category"])

                # Allow users to remove a clothing item
                if st.button("Remove", key=f"remove_{index}"):

                    # Delete the selected item from the wardrobe list
                    st.session_state.closet.pop(index)

                    # Rerun Streamlit to refresh the displayed wardrobe
                    st.rerun()

    # ----------Clothing Compatibility Checker----------                
    st.subheader("Check For Clothing Compatibility")

    # Only use/include clothing items that have extracted ML features
    ready_items = [
        (index, item)
        for index, item in enumerate(st.session_state.closet)
        if "features" in item
    ]

    # At least two clothing items are required for comparison
    if len(ready_items) < 2:
        st.info("Add at least two clothing items with description to compare them")
    else:
        # Create readable dropdown labels and map them to
        # the corresponding item positions in the wardrobe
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

            # Retrieve the wardrobe indexes of the selected items
            first_index = item_options[first_item]
            second_index = item_options[second_item]

            # Prevent users from comparing an item with itself
            if first_index == second_index:
                st.warning("Please pick two different clothing items.")
            else:

                # Retrieve the selected clothing dictionaries
                item_a = st.session_state.closet[first_index]
                item_b = st.session_state.closet[second_index]

                # Send the image and text features of both items
                # to the trained compatibility model
                with st.spinner("Calculating compatibility"):
                    score = predict_compatibility(
                        item_a["features"],
                        item_b["features"]
                    )

                # Covert the model's score from 0-1 into a percentage    
                st.metric(
                    "Predicted Compatibility",
                    f"{score * 100:.2f}%"
                )
    
    # ----------Wardrobe Gallery----------
    st.subheader("Your Wardrobe")

    # ----------Clothing Compatibility Checker---------- 
    st.subheader("Check For Clothing Compatibility")

# ----------Build an Outfit (UI Only - Search algorithm not integrated)
    """ Build an Outfit allows users to select an exisiting clothing item
        as the starting point for future outfit recommendations """
    st.subheader("Build an outfit")

    # User must have at least one clothing item in their wardrobe
    if len(st.session_state.closet) == 0:
        st.info("Add clothing items to your closet to build an outfit")
    else:
        # Create readable dropdown options for each saved clothing item
        # Each option is mapped to its position in the wardrobe list
        outfit_options = {
            f"{index + 1}. {item['name']} ({item['category']})": index
            for index, item in enumerate(st.session_state.closet)
        }

        # Let users choose the clothing item they want to build an outfit around
        selected_name = st.selectbox(
            "Choose an item to build an outfit around",
            options = list(outfit_options.keys()),
            key="outfit_selected"
        )

        # Retrieve the selected clothing item's information
        selected_index = outfit_options[selected_name]
        selected_item = st.session_state.closet[selected_index]

        st.image(
            selected_item["image"],
            caption=selected_item["category"],
            width=250
        )

        if st.button("Generate Outfits"):
            st.info(
                "Outfit-search algorithm yet to be integrated"
            )
else:
# ----------Should I Buy This?----------    
    """ Should I buy This? allows users to evaluate a potential clothing
        purchase by comparing it with items already in their wardrobe"""
    st.header("Should I Buy This?")
    st.write("Upload a photo of a clothing item you're thinking about buying.")

# ----------Shopping Item Upload and Processing----------
    """ Allow users to upload a photograph of the potential purchase
        A unique key distinguishes this uploader from the My Closet uploader"""
    shopping_item = st.file_uploader(
        "Pick a clocthing image", type=["jpg", "jpeg", "png"], key = "shopping_upload"
    )

    # Display additional inputs only after an image is uploaded
    if shopping_item is not None:

        # Show a preview of the potential purchase
        st.image(
            shopping_item, caption="Potential purchase", width=300
        )

        shopping_label = st.selectbox("Select a category", 
                                      ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"],
                                      key = "shopping_category"
                                      )
        # Collect a description of the potential purchase
        # TF-IDF uses this text to generate features for the ML model
        shopping_description = st.text_input(
            "Clothing Description", 
            placeholder="Example: Black denim jeans",
            key="shopping_description"
        )

        # Allow users to enter the item's price if they know it
        # The price will eventually be used to calculate cost per outfit
        clothing_price = st.number_input(
            "Price of the item ($)",
            min_value=0.0,
            value= None,
            step = 1.0,
            placeholder="Enter the price (optional)",
            key="clothing_price"
        )

        # Retrieve the uploaded image as bytes for background removal
        shopping_item_bytes = shopping_item.getvalue()
        
        # Allow users to optinally remove the shopping image's background
        if st.button("Remove Shopping Background"):
            with st.spinner("Removing background. Please wait..."):

                # Process the image using the U2-Net nackground-removal model
                processed_shopping = remove_bg(shopping_item_bytes)
                
                # Convert the processed image into PNG bytes
                # perserve its transparent background
                buffer = BytesIO()
                processed_shopping.save(buffer, format="PNG")

                # Store the processed image in Streamlit session state
                st.session_state.shopping_processed_image = buffer.getvalue()
                
                # Keep a copy of the original image bytes to identify 
                # which uploaded image the processed result belongs to
                st.session_state.shopping_original_bytes = shopping_item_bytes
        
        # Only display the processed image if it corresponds
        # to the currently uploaded shopping image
        if("shopping_processed_image" in st.session_state and st.session_state.get("shopping_original_bytes") == shopping_item_bytes):
            st.image(
                st.session_state.shopping_processed_image, caption="Shopping background removed",
                width = 300
            )

    # ----------Purchase Evaluation----------
    # Evaluate how well a potential purchase matches clothing
    # items that the user already owns        
    if st.button("Evaluate Item", key="evaluate_shopping"):
        
        # Require a shopping image before running the evaluation
        if shopping_item is None:
            st.warning("Upload an image first.")
        
        elif not shopping_description.strip():
            st.warning("Enter a clothing description.")
        
            # The user must have clothing in their wardrobes
            # before compatiblility comparisons can be performed
        elif len(st.session_state.get("closet", [])) == 0:
            st.warning("Add clothing to your closet first!")
        else:
            st.subheader("Purchase Evaluation")
            st.success("Closet ready for evaluation!")
            
            # Open the shopping image and convert it to RGB
            # so it can be processed by ResNet-50
            shopping_image = Image.open(
                BytesIO(shopping_item.getvalue())
            ).convert("RGB")

            with st.spinner("Analyzing the shopping item. Please wait..."):
                """ Extract image features with ResNet-50 and text
                    features with TF-IDF for the potential purchase """
                shopping_features = featurize_photo(
                    shopping_image,
                    shopping_description
                )
            st.success("Shopping item features extracted successfully!")

            # ----------Compatibility Ranking----------
            compatibility_results = []

            """ Compare the shopping item against every clothing item
                that already has extracted ML features """
            for item in st.session_state.closet:

                # Skip items without image and text features
                if "features" not in item:
                    continue

                """ Use the trained compatibility model to predict
                    how well the shopping item matches this wardrobe item"""
                score = predict_compatibility(
                    shopping_features,
                    item["features"]
                )

                # Save the wardrobe item and its prediction
                compatibility_results.append({
                    "item": item,
                    "score": score
                })

            """ Rank wardrobe items from highest to lowest
                predicted compatibility score  """  
            compatibility_results.sort(
                key = lambda result: result["score"],
                reverse = True
            )
            shopping_features = featurize_photo(
                shopping_image, shopping_description
            )
            
            # ----------Purchase Evaluation Results----------
            st.write("Versatility Score")
            st.info("PLACE HOLDER")


            """ Display wardrobe items ranked by their predicted
                compatibility with the potential purchase """
            st.write("Best Matching Items")
            if len(compatibility_results) == 0:
                st.info("No Clothing items available for comparison.")
            else:
                # Arrange the matching items in three columns
                columns = st.columns(3)
                for index, result in enumerate(compatibility_results):
                    item = result["item"]
                    score = result["score"]

                    with columns[index % 3]:

                        # Display the matching clothing item's details
                        st.image(item["image"], width = "stretch")
                        st.write(item["description"])
                        st.caption(item["category"])

                        # Convert the model score into a percentage
                        st.metric(
                            "Predicted Compatibility",
                            f"{score * 100:.2f}%"
                        )

            st.write("Similar clothing items already owned")
            st.info("PLACE HOLDER")

            if clothing_price is not None:
                st.write("Cost Per Outfit")
                st.info("PLACE HOLDER")