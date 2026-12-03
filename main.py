from pathlib import Path
import pandas as pd
from prefect import flow, task, get_run_logger

# Lokasi project dan file
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"


@task(name="Extract CSV Sources")
def extract_sources():
    """Membaca empat sumber CSV."""
    logger = get_run_logger()

    files = {
        "transactions": DATA_DIR / "transactions_1000.csv",
        "customers": DATA_DIR / "customers_200.csv",
        "products": DATA_DIR / "products_30.csv",
        "branches": DATA_DIR / "branches_8.csv",
    }

    # Hentikan proses dengan pesan jelas jika file sumber tidak ada
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"File {name} tidak ditemukan: {path}")

    transactions = pd.read_csv(files["transactions"])
    customers = pd.read_csv(files["customers"])
    products = pd.read_csv(files["products"])
    branches = pd.read_csv(files["branches"])

    logger.info(
        "Jumlah data: transaksi=%s, pelanggan=%s, produk=%s, cabang=%s",
        len(transactions), len(customers), len(products), len(branches)
    )

    return transactions, customers, products, branches


@task(name="Transform and Integrate")
def transform_data(transactions, customers, products, branches):
    """Membersihkan kolom dan menggabungkan tabel berdasarkan ID."""
    logger = get_run_logger()

    # Salin DataFrame agar sumber awal tidak ikut berubah
    transactions = transactions.copy()
    customers = customers.copy()
    products = products.copy()
    branches = branches.copy()

    row_count_before = len(transactions)

    # Rapikan spasi pada kolom teks
    for df in [transactions, customers, products, branches]:
        text_columns = df.select_dtypes(include=["object"]).columns
        for column in text_columns:
            df[column] = df[column].astype("string").str.strip()

    # Hapus duplikasi berdasarkan primary/business key
    transactions = transactions.drop_duplicates(
        subset=["transaction_id"]
    )
    customers = customers.drop_duplicates(subset=["customer_id"])
    products = products.drop_duplicates(subset=["product_id"])
    branches = branches.drop_duplicates(subset=["branch_id"])

    # Konversi kolom tanggal dan numerik
    transactions["transaction_datetime"] = pd.to_datetime(
        transactions["transaction_datetime"], errors="coerce"
    )

    numeric_columns = [
        "quantity", "unit_price", "gross_amount", "discount_pct",
        "discount_amount", "shipping_cost", "tax_amount", "total_amount"
    ]
    for column in numeric_columns:
        transactions[column] = pd.to_numeric(
            transactions[column], errors="coerce"
        )

    # Integrasi transaksi dengan data pelanggan, produk, dan cabang
    integrated = transactions.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_customer")
    )
    integrated = integrated.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_product")
    )
    integrated = integrated.merge(
        branches,
        on="branch_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_branch")
    )

    # Tambahkan kolom analisis
    integrated["transaction_month"] = (
        integrated["transaction_datetime"].dt.to_period("M").astype("string")
    )

    logger.info(
        "Jumlah baris transaksi sebelum transformasi: %s | sesudah transformasi & integrasi: %s",
        row_count_before,
        len(integrated),
    )
    logger.info("Integrasi selesai. Jumlah baris hasil: %s", len(integrated))
    return integrated


@task(name="Validate Integrated Dataset")
def validate_data(df):
    """Memeriksa kelengkapan dan konsistensi hasil integrasi."""
    logger = get_run_logger()

    required_columns = [
        "transaction_id", "customer_id", "product_id", "branch_id",
        "customer_name", "product_name", "branch_name",
        "quantity", "unit_price", "total_amount"
    ]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_columns}")

    if df["transaction_id"].duplicated().any():
        raise ValueError("Ditemukan transaction_id duplikat.")

    if df[["customer_name", "product_name", "branch_name"]].isna().any().any():
        raise ValueError(
            "Ada transaksi yang tidak menemukan pasangan pelanggan, produk, atau cabang."
        )

    if df[["quantity", "unit_price", "total_amount"]].isna().any().any():
        raise ValueError("Ada nilai numerik kosong atau tidak valid.")

    if (df["quantity"] <= 0).any():
        raise ValueError("Quantity harus lebih besar dari nol.")

    if (df["unit_price"] < 0).any() or (df["total_amount"] < 0).any():
        raise ValueError("Nilai harga dan total tidak boleh negatif.")

    logger.info("Validasi berhasil: %s baris lolos pemeriksaan.", len(df))
    return True


@task(name="Load Integrated CSV")
def load_integrated_data(df):
    """Menyimpan dataset hasil integrasi."""
    logger = get_run_logger()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "integrated_retail_sales.csv"
    df.to_csv(output_file, index=False, encoding="utf-8-sig")

    logger.info("File hasil integrasi disimpan: %s", output_file)
    return output_file


@task(name="Create Sales Summaries")
def create_summaries(df):
    """Membuat ringkasan penjualan per kota, kategori, channel, bulan, dan metode pembayaran."""
    logger = get_run_logger()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Ringkasan berdasarkan kota cabang
    by_city = (
        df.groupby("city", dropna=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            sales_total=("total_amount", "sum")
        )
        .reset_index()
        .sort_values("sales_total", ascending=False)
    )
    by_city.to_csv(
        OUTPUT_DIR / "summary_by_city.csv",
        index=False, encoding="utf-8-sig"
    )

    # Ringkasan berdasarkan kategori produk
    by_category = (
        df.groupby("category", dropna=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            quantity_sold=("quantity", "sum"),
            sales_total=("total_amount", "sum")
        )
        .reset_index()
        .sort_values("sales_total", ascending=False)
    )
    by_category.to_csv(
        OUTPUT_DIR / "summary_by_category.csv",
        index=False, encoding="utf-8-sig"
    )

    # Ringkasan berdasarkan channel penjualan
    by_channel = (
        df.groupby("sales_channel", dropna=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            sales_total=("total_amount", "sum")
        )
        .reset_index()
        .sort_values("sales_total", ascending=False)
    )
    by_channel.to_csv(
        OUTPUT_DIR / "summary_by_channel.csv",
        index=False, encoding="utf-8-sig"
    )

    # Ringkasan berdasarkan bulan transaksi
    by_month = (
        df.groupby("transaction_month", dropna=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            sales_total=("total_amount", "sum")
        )
        .reset_index()
        .sort_values("transaction_month", ascending=True)
    )
    by_month.to_csv(
        OUTPUT_DIR / "summary_by_month.csv",
        index=False, encoding="utf-8-sig"
    )

    # Ringkasan berdasarkan metode pembayaran
    by_payment = (
        df.groupby("payment_method", dropna=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            sales_total=("total_amount", "sum")
        )
        .reset_index()
        .sort_values("sales_total", ascending=False)
    )
    by_payment.to_csv(
        OUTPUT_DIR / "summary_by_payment_method.csv",
        index=False, encoding="utf-8-sig"
    )

    logger.info("File ringkasan berhasil dibuat.")
    print("\nRingkasan penjualan per kota:")
    print(by_city.to_string(index=False))
    return True


@flow(name="Indonesian Retail CSV Integration")
def retail_etl_flow():
    """Orkestrasi seluruh proses ETL."""
    logger = get_run_logger()
    logger.info("=== Memulai pipeline ETL retail ===")

    # EXTRACT
    transactions, customers, products, branches = extract_sources()

    # TRANSFORM & INTEGRATE
    integrated = transform_data(
        transactions, customers, products, branches
    )

    # VALIDATE
    validate_data(integrated)

    # LOAD
    output_file = load_integrated_data(integrated)

    # SUMMARY
    create_summaries(integrated)

    logger.info("=== Pipeline ETL selesai ===")
    return str(output_file)


if __name__ == "__main__":
    retail_etl_flow()