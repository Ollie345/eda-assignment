"""
Amazon reviews EDA script (extract → transform → load → checks → plots).

---------------------------------------------------------------------------
HOW TO SET UP A VIRTUAL ENVIRONMENT (venv) AND INSTALL PACKAGES
---------------------------------------------------------------------------
This script uses only the Python standard library plus: pandas, plotly.

1. Open Terminal (macOS/Linux) or Command Prompt / PowerShell (Windows).

2. Go to the folder that contains this file, for example:
       cd path/to/CO7043

3. Create a virtual environment named "venv":
       macOS / Linux:   python3 -m venv venv
       Windows:         py -m venv venv

4. Activate the virtual environment (you must do this every new terminal session):
       macOS / Linux:   source venv/bin/activate
       Windows (cmd):   venv\\Scripts\\activate.bat
       Windows (PS):  venv\\Scripts\\Activate.ps1

5. Upgrade pip (optional but recommended), then install what this script needs:
       python -m pip install --upgrade pip
       pip install pandas plotly

6. Run this script (with your data file in the same folder, or fix the path in main):
       python eda_new.py

7. When you are finished, you can leave the venv:
       deactivate

Note: plotly charts open in your web browser by default (fig.show()).
---------------------------------------------------------------------------
"""

# import json and gzip to open the json / gzip file
# import pandas to work with the data in a DataFrame
# import plotly.express to plot the data
import json
import pandas as pd
import gzip
import plotly.express as px

# =============================================================================
# STEP 1: EXTRACT
# First this is to extract the data from the json.gz file
# Then open the compressed JSON file given in the filepath and read each review
# =============================================================================

def extract(filepath):
    """
    This function will open the .json.gz file in the same filepath as the script and load all reviews in it into a list.
    File path is define towards the end of the script.
    """
    reviews = [] # This is a list to store all the reviews in the file

    try:
        with gzip.open(filepath, 'rt', encoding='utf-8') as f: # This is to us the gzip library to open the file and read as text "rt" and "encoding='utf-8'" means to encode the text in utf-8 format in the same filepath as the script
            for line in f: # This is to iterate through each line in the file
                review = json.loads(line) # This is to convert each of the lines into a dictionary
                reviews.append(review) # This is to append or add each review to the list
        print(f"Extracted {len(reviews)} reviews from file.") # This prints the number of reviews that we have successfully extracted from the file

    except FileNotFoundError:
        print("ERROR: File not found. Make sure the .json.gz file is in the same folder as this script.")# Print this error message if the file is not found in the same folder as the script
    except Exception as e:
        print(f"ERROR loading file: {e}")# Print this error message if there is an error in loading the file

    return reviews


# =============================================================================
# STEP 2 TRANSFORM:
# =============================================================================

def transform(reviews):
    """
    This loops through each review and pulls out the fields we need.
    It will also clean and validate the data as we go.
    Then lastly it will return a clean list of dictionaries ready for a DataFrame.
    """
    cleaned = [] # This is a list to store all the cleaned reviews like we did for the reviews in the function above

    for review in reviews: # iterate through each of the reviews in the reviews = []
       
        # Get using hashmap method and store each review in variables as they are, to be used later in the script
        product_id    = review.get('asin')
        review_text   = review.get('reviewText')
        rating        = review.get('overall')
        review_date   = review.get('reviewTime')
        # End of storing each review in variables as they are, to be used later in the script

        # Each oof this will skip reviews, overall, asin, reviewTime if it is missing essential fields for data quality
        if not product_id or not review_text or not rating or not review_date:
            continue
       
       
        # Start of finding id,name, and summary or an empty string if it is missing and storing each of them in variables to be used later in the script
        reviewer_id   = review.get('reviewerID', 'Unknown')
        reviewer_name = review.get('reviewerName', 'Unknown')
        summary       = review.get('summary', '')
        # End of finding id,name, and summary or an empty string if it is missing and storing each of them in variables to be used later in the script
       
        # Clean the vote column to string then int to remove commas and replace missing votes because it can be "1,234" or missing
        raw_vote = review.get('vote', '0') # Get what is in the vote column and if it is missing, replace with a '0'
        clean_vote = str(raw_vote).replace(',', '') # After getting in the above, then convert the vote column to a string and remove the commas and store it in a variable
        try:
            helpful_votes = int(clean_vote) # try to run safely: Convert the vote column to an integer
        except ValueError:
            helpful_votes = 0 # If the conversion fails, default to 0

        # Validate rating is between 1 and 5
        try:
            rating = float(rating) # try to run safely: Convert rating to  float
            if rating < 1 or rating > 5: # check if the rating is between 1 and 5 and if not, skip the review
                continue
        except (ValueError, TypeError):
            continue # check the type and value of the rating and skip the review if the rating is not a number

        # Build one clean row (like one track row in the Spotify DataFrame) more creating a table with rows for each review
        clean_review = {
            'asin'         : product_id,
            'reviewer_id'  : reviewer_id,
            'reviewer_name': reviewer_name,
            'rating'       : int(rating),
            'review_text'  : review_text,
            'summary'      : summary,
            'helpful_votes': helpful_votes,
            'review_date'  : review_date
        }

        cleaned.append(clean_review) # add the cleaned review to the cleaned reviews list

    print(f"Transform complete. {len(cleaned)} reviews kept after cleaning.")
    return cleaned


# =============================================================================
# STEP 3: LOAD
# =============================================================================

def load(cleaned_reviews):
    """
    1. This would help convert the cleaned reviews into a pandas DataFrame.
    2. This would also convert the date column and extracts year/month for time analysis.
    """
    df = pd.DataFrame(cleaned_reviews) # using the pandas library to convert the cleaned_reviews into a pandas DataFrame

    # Convert date strings to proper datetime objects this will help us ask questions like "how many reviews per month?"
    df['review_date'] = pd.to_datetime(
        df['review_date'],
        errors='coerce'
    )

    # Drop rows where date conversion failed
    df = df.dropna(subset=['review_date'])

    # Extract year and month for time effects analysis
    df['year']  = df['review_date'].dt.year
    df['month'] = df['review_date'].dt.month

    # Remove duplicate reviews of the same reviewer on the same product
    df = df.drop_duplicates(subset=['reviewer_id', 'asin'])

    # Clean index after dropping rows
    df = df.reset_index(drop=True)

    print(f"\nDataFrame created: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {df.columns.tolist()}")

    return df


# =============================================================================
# DATA QUALITY CHECK (Week 3)
# This follows exactly the check_data() pattern taught in Week 3
# Validates the DataFrame before we run any analysis on it
# =============================================================================

def check_data(df):
    """
    Runs quality checks on the DataFrame before analysis.
    Returns True if data passes all checks, False if any check fails.
    Follows the check_data() pattern from Week 3.
    """
    print("\n--- RUNNING DATA QUALITY CHECKS ---")

    # Check 1: Is the DataFrame empty?
    # Directly from Week 3 - if df.empty, nothing to analyse
    if df.empty:
        print("ERROR: No reviews imported. DataFrame is empty.")
        return False

    # Check 2: Check for duplicate reviewer/product combinations
    # Using reviewer_id + asin as a combined primary key (like played_at in Week 3)
    is_unique = not df.duplicated(subset=['reviewer_id', 'asin']).any()
    if not is_unique:
        print("WARNING: Duplicate reviewer/product combinations found.")
    else:
        print("PASS: No duplicate entries found.")

    # Check 3: Check for null values
    # Directly from Week 3 - df.isnull().values.any()
    if df.isnull().values.any():
        print("WARNING: Null values found in the DataFrame.")
        print(df.isnull().sum())
    else:
        print("PASS: No null values found.")

    # Check 4: Confirm rating values are all valid (1-5)
    invalid_ratings = df[~df['rating'].between(1, 5)]
    if not invalid_ratings.empty:
        print(f"WARNING: {len(invalid_ratings)} rows with invalid ratings found.")
    else:
        print("PASS: All ratings are valid (1-5).")

    print("Data quality checks complete.\n")
    return True


# =============================================================================
# SELECT PRODUCTS
# Pick at least 3 products with enough reviews to analyse meaningfully
# =============================================================================

def select_products(df, min_reviews=30, num_products=3):
    """
    Selects the top products by review count for EDA.
    Only picks products with at least min_reviews reviews.
    """
    product_counts = df['asin'].value_counts()
    eligible       = product_counts[product_counts >= min_reviews]
    selected       = eligible.head(num_products).index.tolist()

    print("--- PRODUCTS SELECTED FOR ANALYSIS ---")
    for asin in selected:
        print(f"  ASIN: {asin}  |  Reviews: {product_counts[asin]}")

    return selected


# =============================================================================
# ANALYSE & VISUALISE (Week 4)
# Uses value_counts() and Plotly - exactly as taught in Week 4
# Runs for each selected product individually
# =============================================================================

def analyse_product(df, asin):
    """
    Runs summary statistics and produces visualisations for one product.
    Follows the Week 4 pattern: value_counts() + plotly.express charts.
    """
    print(f"\n{'='*50}")
    print(f"ANALYSIS FOR PRODUCT: {asin}")
    print(f"{'='*50}")

    # Filter to just this product's reviews
    product_df = df[df['asin'] == asin].copy()

    # ------------------------------------------------------------------
    # SUMMARY STATISTICS
    # ------------------------------------------------------------------
    total_reviews  = len(product_df)
    average_rating = product_df['rating'].mean()
    median_rating  = product_df['rating'].median()
    total_helpful  = product_df['helpful_votes'].sum()

    print(f"Total reviews    : {total_reviews}")
    print(f"Average rating   : {average_rating:.2f} / 5")
    print(f"Median rating    : {median_rating}")
    print(f"Total helpful votes: {total_helpful}")

    # Rating distribution using value_counts() - taught in Week 4
    print(f"\nRating distribution:")
    rating_counts = product_df['rating'].value_counts().sort_index()
    print(rating_counts)

    # ------------------------------------------------------------------
    # VISUALISATION 1: Rating Distribution Bar Chart (Week 4 - Plotly)
    # Follows the pattern: build a counts DataFrame, then plot with px
    # ------------------------------------------------------------------
    rating_df = product_df['rating'].value_counts()\
                .rename_axis('rating')\
                .reset_index(name='count')\
                .sort_values('rating')

    fig1 = px.bar(
        rating_df,
        x='rating',
        y='count',
        title=f'Rating Distribution - Product {asin}',
        labels={'rating': 'Star Rating', 'count': 'Number of Reviews'},
        color='count',
        color_continuous_scale='Blues'
    )
    fig1.show()

    # ------------------------------------------------------------------
    # VISUALISATION 2: Reviews Over Time (time effects)
    # Checks whether review volume changes by year - required by brief
    # ------------------------------------------------------------------
    time_df = product_df.groupby('year').size()\
              .reset_index(name='review_count')

    fig2 = px.line(
        time_df,
        x='year',
        y='review_count',
        title=f'Reviews Over Time - Product {asin}',
        labels={'year': 'Year', 'review_count': 'Number of Reviews'},
        markers=True
    )
    fig2.show()

    # ------------------------------------------------------------------
    # VISUALISATION 3: Average Rating Per Year
    # Shows whether ratings improved or declined over time
    # ------------------------------------------------------------------
    rating_time_df = product_df.groupby('year')['rating'].mean()\
                    .reset_index(name='avg_rating')

    fig3 = px.line(
        rating_time_df,
        x='year',
        y='avg_rating',
        title=f'Average Rating Over Time - Product {asin}',
        labels={'year': 'Year', 'avg_rating': 'Average Star Rating'},
        markers=True
    )
    fig3.show()

    # ------------------------------------------------------------------
    # VISUALISATION 4: Helpful Votes vs Rating (Bubble Chart)
    # Brief specifically asks for bubble charts
    # Bubble size = number of reviews at that rating
    # ------------------------------------------------------------------
    bubble_df = product_df.groupby('rating').agg(
        helpful_votes=('helpful_votes', 'sum'),
        review_count=('rating', 'count')
    ).reset_index()

    fig4 = px.scatter(
        bubble_df,
        x='rating',
        y='helpful_votes',
        size='review_count',
        title=f'Helpful Votes vs Rating (Bubble Chart) - Product {asin}',
        labels={
            'rating'       : 'Star Rating',
            'helpful_votes': 'Total Helpful Votes',
            'review_count' : 'Number of Reviews'
        },
        color='rating',
        color_continuous_scale='Viridis'
    )
    fig4.show()

    return product_df


# =============================================================================
# MAIN (Weeks 1 & 2)
# Entry point - same structure as the main() function taught in Week 2
# Without calling main(), nothing happens when you run the file in IDLE
# =============================================================================

def main():

    FILEPATH = "Industrial_and_Scientific.json.gz"

    print("=" * 50)
    print("CO7043 Assignment 1 - Amazon Reviews EDA")
    print("=" * 50)

    # EXTRACT
    raw_reviews = extract(FILEPATH)

    # TRANSFORM
    cleaned_reviews = transform(raw_reviews)

    # LOAD
    df = load(cleaned_reviews)

    # CHECK (Week 3 - must pass before we analyse)
    if not check_data(df):
        print("Data quality checks failed. Stopping.")
        return

    # SELECT PRODUCTS
    selected_asins = select_products(df, min_reviews=30, num_products=3)

    if not selected_asins:
        print("No products found with enough reviews. Try lowering min_reviews.")
        return

    # ANALYSE each selected product (Week 4)
    for asin in selected_asins:
        analyse_product(df, asin)

    # Save cleaned data
    df.to_csv("cleaned_reviews.csv", index=False)
    print("\nCleaned data saved to cleaned_reviews.csv")


# Run the script (Week 2 guard - without this nothing executes in IDLE)
if __name__ == "__main__":
    main()