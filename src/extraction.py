import pandas as pd
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv

load_dotenv()
#Récupération des paramètres
user = os.getenv("DB_USER")
password = os.getenv("DB_PASSWORD")
host = os.getenv("DB_HOST")
port = os.getenv("DB_PORT")
db_name = os.getenv("DB_NAME")
url=f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"

def extract_data():

    engine = create_engine(url)

    query = """
    SELECT *
    FROM ml_schema.ml_annonces
    """

    df = pd.read_sql(query, engine)

    print("Data extracted successfully")
    print(df.shape)

    return df


if __name__ == "__main__":
    df = extract_data()
    print(df.head())