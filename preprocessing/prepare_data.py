from data.dataset import Dataset


def main() -> None:
    adult_census_data = Dataset("adult.csv", "uciml/adult-census-income")
    dataset = adult_census_data.dataset

    dataset = adult_census_data.remove_features(["fnlwgt","education"])
    dataset = adult_census_data.rename_columns({
        "income": "target"
    })

    print("===TARGET DISTRIBUTION===\n",dataset.value_counts("target", normalize=True)) # type: ignore


    dataset.to_csv("./artifacts/dataset/adult_census_cleaned.csv")
    




if __name__ == "__main__":
    main()