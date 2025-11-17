import csv

input_file = "SMSSpamCollection"
output_file = "emails.csv"

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8", newline="") as outfile:

    writer = csv.writer(outfile)
    writer.writerow(["label", "text"])  # CSV header

    for line in infile:
        parts = line.split("\t", 1)  # Split only into 2 pieces
        if len(parts) == 2:
            label, text = parts
            writer.writerow([label, text.strip()])

print("Conversion complete! File saved as emails.csv")

