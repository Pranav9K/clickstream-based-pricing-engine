from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "ModelData"
VIS_DIR = BASE_DIR / "Visualizations"
STREAMLIT_DIR = BASE_DIR / "streamlit_assets"

FEATURE_COLS = [
    "price_usd",
    "cost_usd",
    "click_velocity",
    "cart_to_view_ratio",
    "gross_margin_pct",
]
TARGET_COL = "conversion_rate"


def load_and_prepare_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw clickstream datasets and engineer per-product behavioral features."""
    df_events = pd.read_csv(data_dir / "events.csv")
    df_products = pd.read_csv(data_dir / "products.csv")
    df_sessions = pd.read_csv(data_dir / "sessions.csv")
    df_customers = pd.read_csv(data_dir / "customers.csv")

    df_merged = pd.merge(df_events, df_products, on="product_id", how="left")
    df_merged = pd.merge(df_merged, df_sessions, on="session_id", how="left")
    masterdf = pd.merge(df_merged, df_customers, on="customer_id", how="left")

    purchase_events = masterdf[masterdf["event_type"] == "purchase"]
    purchased_sessions = set(purchase_events["session_id"])

    page_views = (
        masterdf[masterdf["event_type"] == "page_view"]
        .groupby("product_id")
        .size()
        .rename("page_view")
    )
    add_to_carts = (
        masterdf[masterdf["event_type"] == "add_to_cart"]
        .groupby("product_id")
        .size()
        .rename("add_to_cart")
    )

    cart_events = masterdf[masterdf["event_type"] == "add_to_cart"].copy()
    # Only add_to_cart events carry product_id; attribute session purchases back to carted items.
    cart_events["is_purchased"] = cart_events["session_id"].isin(purchased_sessions).astype(int)
    product_purchases = (
        cart_events.groupby("product_id")["is_purchased"].sum().rename("purchase_count")
    )

    product_base = df_products.set_index("product_id")[["price_usd", "cost_usd", "category"]]
    features_df = (
        product_base.join(page_views, how="left")
        .join(add_to_carts, how="left")
        .join(product_purchases, how="left")
        .fillna(0)
    )

    features_df["click_velocity"] = features_df["page_view"]
    features_df["cart_to_view_ratio"] = (
        features_df["add_to_cart"] / features_df["page_view"].fillna(0)
    )
    features_df["conversion_rate"] = (
        features_df["purchase_count"] / features_df["page_view"].fillna(0)
    )
    features_df["gross_margin_pct"] = (
        (features_df["price_usd"] - features_df["cost_usd"]) / features_df["price_usd"]
    ).fillna(0)

    return purchase_events, features_df.reset_index()


def train_model(
    features_df: pd.DataFrame,
) -> tuple[RandomForestRegressor, float, float]:
    """Train the conversion-rate Random Forest Regressor and return test MAE and R2."""
    X = features_df[FEATURE_COLS]
    y = features_df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return model, mae, r2


def dynamic_pricing_engine(
    product_id: float,
    test_features_df: pd.DataFrame,
    trained_model: RandomForestRegressor,
) -> tuple[float, float, float, list[tuple[float, float]]]:
    """Simulate 100 candidate prices for a product and return the profit-maximizing price."""
    prod_data = test_features_df[test_features_df["product_id"] == product_id].iloc[0]

    wholesale_cost = prod_data["cost_usd"]
    original_price = prod_data["price_usd"]
    click_velocity = prod_data["click_velocity"]
    cart_ratio = prod_data["cart_to_view_ratio"]

    simulated_prices = np.linspace(wholesale_cost + 1.0, original_price * 2.5, 100)
    best_price = original_price
    max_expected_profit = -float("inf")
    optimization_records = []

    for sim_price in simulated_prices:
        sim_margin = (sim_price - wholesale_cost) / sim_price
        input_payload = pd.DataFrame(
            [
                {
                    "price_usd": sim_price,
                    "cost_usd": wholesale_cost,
                    "click_velocity": click_velocity,
                    "cart_to_view_ratio": cart_ratio,
                    "gross_margin_pct": sim_margin,
                }
            ]
        )

        predicted_conversion = trained_model.predict(input_payload)[0]
        expected_profit = (sim_price - wholesale_cost) * (
            predicted_conversion * click_velocity
        )
        optimization_records.append((sim_price, expected_profit))

        if expected_profit > max_expected_profit:
            max_expected_profit = expected_profit
            best_price = sim_price

    return (
        original_price,
        round(best_price, 2),
        round(max_expected_profit, 2),
        optimization_records,
    )


def save_visualizations(
    purchase_events: pd.DataFrame,
    pricing_model: RandomForestRegressor,
    orig_price: float,
    optimized_price: float,
    optimization_records: list[tuple[float, float]],
    vis_dir: Path = VIS_DIR,
) -> None:
    """Generate and save evaluation and optimization charts to disk."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 5))
    sns.histplot(data=purchase_events, x="amount_usd", bins=40, color="teal", kde=True)
    plt.title(
        "Distribution of Final Order Checkout Values (Shopping Cart Totals)",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Total Order Value (USD)", fontsize=12)
    plt.ylabel("Number of Complete Transactions", fontsize=12)
    plt.tight_layout()
    plt.savefig(vis_dir / "price_distribution_chart.png", dpi=300, bbox_inches="tight")
    plt.close()

    feature_importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "Importance": pricing_model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=True)

    plt.figure(figsize=(10, 5))
    plt.barh(
        feature_importance_df["Feature"],
        feature_importance_df["Importance"],
        color="royalblue",
    )
    plt.title(
        "Feature Importance of Ecommerce Conversion Rates",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Statistical Importance Weight", fontsize=12)
    plt.ylabel("Feature Signals", fontsize=12)
    plt.tight_layout()
    plt.savefig(
        vis_dir / "feature_importance_of_conversion_rates.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    plot_df = pd.DataFrame(
        optimization_records, columns=["Simulated_Price", "Expected_Profit"]
    )
    plt.figure(figsize=(11, 5))
    plt.plot(
        plot_df["Simulated_Price"],
        plot_df["Expected_Profit"],
        color="darkorange",
        linewidth=3,
        label="Expected Profit Curve",
    )
    plt.axvline(
        x=optimized_price,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Optimized Target Price (${optimized_price})",
    )
    plt.axvline(
        x=orig_price,
        color="blue",
        linestyle=":",
        linewidth=2,
        label=f"Original Catalog Price (${orig_price:.2f})",
    )
    plt.title(
        "Revenue Optimization Curve via Demand Elasticity Search",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Simulated Store Price Point (USD)", fontsize=12)
    plt.ylabel("Projected Expected Profit Stream (USD)", fontsize=12)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(vis_dir / "revenue_optimization_curve.png", dpi=300, bbox_inches="tight")
    plt.close()


def export_streamlit_assets(
    pricing_model: RandomForestRegressor,
    features_df: pd.DataFrame,
    assets_dir: Path = STREAMLIT_DIR,
) -> None:
    """Serialize trained model, schema, and engineered features for the Streamlit app."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pricing_model, assets_dir / "dynamic_pricing_rf_model.pkl")
    joblib.dump(FEATURE_COLS, assets_dir / "model_feature_schema.pkl")
    features_df.to_csv(assets_dir / "features_df.csv", index=False)


def main() -> None:
    purchase_events, features_df = load_and_prepare_data()
    pricing_model, mae, r2 = train_model(features_df)
    orig, optimized, profit, details = dynamic_pricing_engine(
        product_id=4.0, test_features_df=features_df, trained_model=pricing_model
    )
    save_visualizations(
        purchase_events, pricing_model, orig, optimized, details
    )
    export_streamlit_assets(pricing_model, features_df)
    print(f"Pipeline complete | MAE: {mae:.4f} | R2: {r2:.4f} | Product #4 optimal: ${optimized:.2f} (profit ${profit:.2f})")


if __name__ == "__main__":
    main()
