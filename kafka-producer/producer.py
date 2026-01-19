from confluent_kafka import Producer
import csv
import json
import time

input_file = "crimes_1gb.csv"
kafka_topic = "crime-events"
kafka_url = "kafka:9092"

def receipt(err, msg):
    if err is not None:
        print("❌ Error:", err)
    else:
        print(f"✔ Sent to {msg.topic()}: {msg.value().decode('utf-8')}")


if __name__ == "__main__":

    producer = Producer({"bootstrap.servers": kafka_url})
    print("🚀 Kafka Producer started")

    with open(input_file, encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:

            crime_info = {
                "id": row["ID"],
                "case_number": row["Case Number"],
                "date": row["Date"],
                "block": row["Block"],
                "iucr": row["IUCR"],
                "primary_type": row["Primary Type"],
                "description": row["Description"],
                "location_description": row["Location Description"],
                "arrest": row["Arrest"],
                "domestic": row["Domestic"],
                "beat": row["Beat"],
                "district": row["District"],
                "ward": row["Ward"],
                "community_area": row["Community Area"],
                "fbi_code": row["FBI Code"],
                "x_coordinate": row["X Coordinate"],
                "y_coordinate": row["Y Coordinate"],
                "year": row["Year"],
                "updated_on": row["Updated On"],
                "latitude": row["Latitude"],
                "longitude": row["Longitude"],
                "location": row["Location"]
            }

            producer.produce(
                kafka_topic,
                key="crime",
                value=json.dumps(crime_info),
                callback=receipt
            )

            producer.flush()
            time.sleep(0.1)

    print("🏁 Finished sending all rows.")
