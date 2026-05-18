import pandas as pd
import numpy as np
from src.extraction import extract_data

def log_transformation(df,col):

    df[f'log_{col}']=np.log10(df[col])
    return df

def create_ratio(df,num_col,sur_col,nvl_col):

    df[nvl_col]=df[num_col]/df[sur_col]

    return df

def interaction(df,colA,colb,nvl_col):

    df[nvl_col]=df[colA] * df[colb]
    return df

if __name__ == "__main__":

    # Charger les données
    df = extract_data()

    print("Dataset chargé :", df.shape)


    df = log_transformation(df, "prix")


    
    df = interaction(
        df,
        colA="surface",
        colb="nb_pieces",
        nvl_col="surface_pieces_interaction"
    )

   
    print("Feature engineering terminé")

    print(df.head())
    df.to_csv("data/raw/raw_modifies.csv",index=False)