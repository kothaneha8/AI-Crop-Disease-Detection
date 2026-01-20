from icrawler.builtin import BingImageCrawler
import os

def download_plant_images(keyword, num_images=50, output_directory="dataset"):
    """
    Downloads images for the given plant disease or healthy condition.
    
    Parameters:
    - keyword: Search term (e.g., "Tomato leaf blight")
    - num_images: Number of images to download
    - output_directory: Base directory to store images
    """
    # Create a subdirectory path based on keyword
    sanitized_keyword = keyword.replace(" ", "_").lower()
    target_dir = output_directory

    # Ensure directory exists
    os.makedirs(target_dir, exist_ok=True)

    # Create the crawler
    crawler = BingImageCrawler(storage={"root_dir": target_dir})
    crawler.crawl(keyword=keyword, max_num=num_images)
    print(f"✅ Downloaded {num_images} images for '{keyword}' to '{target_dir}'")

# 🌱 Crop disease dictionary with 3 categories
plant_queries = {
    "Tomato": {
        "Healthy": "Healthy tomato plant leaves",
        "Diseased": "Tomato leaf blight",
        "Symptomised": "Early symptoms of tomato leaf blight"
    },
    "Citrus": {
        "Healthy": "Healthy citrus leaves",
        "Diseased": "Citrus canker",
        "Symptomised": "Early signs of citrus canker"
    },
    "Potato": {
        "Healthy": "Healthy potato leaves",
        "Diseased": "Potato late blight",
        "Symptomised": "Initial symptoms of potato late blight"
    },
    "Wheat": {
        "Healthy": "Healthy wheat plant leaves",
        "Diseased": "Wheat yellow rust",
        "Symptomised": "Early yellow rust symptoms in wheat"
    },
    "Rice": {
        "Healthy": "Healthy rice leaves",
        "Diseased": "Rice blast disease",
        "Symptomised": "Early symptoms of rice blast"
    }
}

# 🚀 Start downloading images for each crop and condition
for crop, conditions in plant_queries.items():
    for condition, keyword in conditions.items():
        folder = f"dataset/{crop}/{condition}"
        download_plant_images(keyword=keyword, num_images=50, output_directory=folder)

# 🌿 Additional Example usage for more crops and conditions
plant_queries = {
    "dataset/Tomato/Diseased": "Tomato leaf blight",
    "dataset/Tomato/Healthy": "Tomato healthy",
    "dataset/Citrus/Diseased": "Citrus canker",
    "dataset/Citrus/Healthy": "Citrus healthy",
    "dataset/Potato/Diseased": "Potato late blight",
    "dataset/Potato/Healthy": "Potato healthy",
    "dataset/Wheat/Diseased": "Wheat yellow rust",
    "dataset/Wheat/Healthy": "Wheat healthy",
    "dataset/Rice/Diseased": "Rice blast",
    "dataset/Rice/Healthy": "Rice healthy",
}

# 🚀 Start downloading images for additional crops and conditions
for folder, keyword in plant_queries.items():
    download_plant_images(keyword=keyword, num_images=50, output_directory=folder)
