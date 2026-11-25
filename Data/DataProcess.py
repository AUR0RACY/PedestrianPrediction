import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

# The goal of this work is to isolate useful data into a plain list form for future
# use.
# The original data was a bunch of XML files, which is compressed and hard to use.
# The data we care are the coordinates
# Locate the XML relative to DataProcess.py
# Find the annotation folder
data_path = Path(__file__).resolve().parent / "raw_annotations"

# Get all XML files
xml_files = sorted(data_path.rglob("*.xml"))
print("Number of XML files:", len(xml_files))

# Step 1: Clean all the data, only extract those x-y location, p-id, and frame-id
cleaned_pedestrian_track = []

# Go through each XML file
for xml_path in xml_files:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get all tracks
    tracks = root.findall("track")

    # Get video information
    set_id = xml_path.parent.name
    video_id = xml_path.stem.replace("_annt", "")

    # Check the object type of each track
    # Only keep those with label = pedestrian
    pedestrian_track = []
    for track in tracks:
        if track.get("label") == "pedestrian":
            pedestrian_track.append(track)

    for pedestrian in pedestrian_track:
        for box in pedestrian.findall("box"):
            # Find the id of that pedestrian
            pid = box.find("attribute[@name='id']")
            # Get frame number
            frame = int(box.get("frame"))
            # Get x, y coordinates
            # We chose to set our x-coordinate as the average of the two ends of the box
            x = round((float(box.get("xtl")) + float(box.get("xbr"))) / 2, 2)
            y = round(float(box.get("ybr")),2)
            cleaned_pedestrian_track.append([set_id, video_id, pid.text, frame, x, y])

# Convert list to DataFrame
df = pd.DataFrame(
    cleaned_pedestrian_track,
    columns=["set_id", "video_id","ped_id", "frame", "x", "y"]
)

# Now, we need to ensure that the frame is contineous AND length > 180
df_copy = df.sort_values(
    by=["set_id", "video_id", "ped_id", "frame"]
).copy()

# Group by pedestrian
groups = ["set_id", "video_id", "ped_id"]

df_copy["segment_id"] = 0

# Check each pedestrian
for ped_id, pedestrian in df_copy.groupby(groups):

    previous_frame = None
    segment = 1

    # Check each frame
    for index, row in pedestrian.iterrows():

        frame = row["frame"]

        # If frames are not continuous, start a new segment
        if previous_frame is not None:
            if frame != previous_frame + 1:
                segment += 1

        # Save segment ID
        df_copy.loc[index, "segment_id"] = segment

        previous_frame = frame


# Step 2: We only want segments with length > 6s. And we want to trim all of
# those > 6s to be 6s for future ML design.
# Group by pedestrian
new_segment_id = 1
cleaned_data = []

for ped_id, pedestrian in df_copy.groupby(
    ["set_id", "video_id", "ped_id"]
):

    # Each pedestrian may have several continuous segments
    for segment, data in pedestrian.groupby("segment_id"):

        # Check if there are enough consecutive frames
        if len(data) >= 180:

            # Only take the first 181 frames
            data = data.iloc[:180].copy()

            # Give this segment a new ID
            data["segment_id"] = new_segment_id

            cleaned_data.append(data)

            new_segment_id += 1

            # Only keep one segment per pedestrian
            break

# Save as
df_clean = pd.concat(cleaned_data, ignore_index=True)

print("Number of segments:", df_clean["segment_id"].nunique())
print("Total rows:", len(df_clean))
df_clean.to_csv("cleaned_pedestrian.csv", index=False)

print("CSV saved successfully!")
print("Total rows:", len(df))
print(df.groupby("set_id").size())
# Read the CSV again
check_df = pd.read_csv("cleaned_pedestrian.csv")

print("Original DataFrame:", len(df))
print("Saved CSV:", len(check_df))
print(check_df.groupby("set_id").size())
