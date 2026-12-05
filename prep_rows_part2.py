import pandas as pd

CSV_PATH = "data/bot_detection_data.csv"
START, END = 2000, 12500  # part 2 = rows 2000-12499 (rows 0-1999 are already done)

df = pd.read_csv(CSV_PATH)
print("Total rows:", len(df))
print("User ID unique:", df["User ID"].is_unique)

# my chunk, part 2 = rows 2000-12499 of the file (we're replacing existing text)
my_rows = df.iloc[START:END]

bots = my_rows[my_rows["Bot Label"] == 1]
humans = my_rows[my_rows["Bot Label"] == 0]
print("Bots:", len(bots), "| Humans:", len(humans))

my_rows[["User ID", "Bot Label"]].to_csv(
    "rows_to_fill_part2.csv", index=True, index_label="row_index"
)
print("Saved", len(my_rows), "rows to rows_to_fill_part2.csv")
