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
engine=create_engine( f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}")

#Extraction de OBT depuis ml_schema
df=pd.read_sql("select * from ml_schema.ml_annonces",engine)
print(df.head())

df.to_csv("data/raw/raw_brute.csv",index=False)