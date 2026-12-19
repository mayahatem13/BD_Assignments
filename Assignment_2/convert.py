
import json
import csv

# Read JSON
with open("mds.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Convert ratings to float
for record in data:
    rating = record.get("imdb_rating")

    if rating is None or str(rating).strip() == "":
        record["imdb_rating"] = ""
    else:
        try:
            rating_value = str(rating).strip().split("/")[0]
            record["imdb_rating"] = float(rating_value)
        except (ValueError, TypeError):
            record["imdb_rating"] = ""

# Write updated CSV
fieldnames = list(data[0].keys())

with open("mds.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(data)

# Verify conversion
valid_ratings = [
    r["imdb_rating"]
    for r in data
    if isinstance(r["imdb_rating"], float)
]

print("Conversion completed!")
print("Total records:", len(data))
print("Valid float ratings:", len(valid_ratings))
print("Missing/invalid ratings:", len(data) - len(valid_ratings))

print("\nFirst 10 ratings:")
for record in data[:10]:
    print(record["name"], ":", record["imdb_rating"])
