import pandas as pd

df = pd.read_csv("output/integrated_retail_sales.csv")

# Sesuaikan nama kolom jika di dataset/main.py berbeda (misal: total_amount / total_price / omzet)
total_omzet = df["total_amount"].sum()
top_5_produk = (
    df.groupby("product_name", dropna=False)["total_amount"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)
kota_cabang_terbanyak = (
    df.groupby("city_branch", dropna=False)["transaction_id"]
    .count()
    .sort_values(ascending=False)
)
omzet_channel = (
    df.groupby("sales_channel", dropna=False)["total_amount"]
    .sum()
    .sort_values(ascending=False)
)
trx_status = (
    df.groupby("order_status", dropna=False)["transaction_id"]
    .count()
    .sort_values(ascending=False)
)

print("Total omzet:", f"Rp {total_omzet:,.0f}".replace(",", "."))
print("\n5 Produk omzet terbesar:\n", top_5_produk)
print("\nKota cabang transaksi terbanyak:\n", kota_cabang_terbanyak.head(1))
print("\nOmzet per sales_channel:\n", omzet_channel)
print("\nJumlah transaksi per order_status:\n", trx_status)