import os
import json

folder_path = r"C:\Users\sondo\OneDrive - Alexandria National University\Desktop\pattern final\TinyStories_all_data"
selected_files = ['data00.json', 'data01.json']

stories = []

for file_name in selected_files:
    file_path = os.path.join(folder_path, file_name)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            print(f"Loaded {len(data)} items from {file_name}")

            for story_obj in data:
                if isinstance(story_obj, dict):
                    story = story_obj.get("story", "").strip()
                    if story:
                        stories.append(story)
                else:
                    print(f"Warning: item in {file_name} is not a dict")
    except Exception as e:
        print(f"Error reading {file_name}: {e}")

max_stories = 1000
stories = stories[:max_stories]

output_path = os.path.join(folder_path, "cleaned_stories.txt")
with open(output_path, "w", encoding="utf-8") as f:
    for s in stories:
        f.write(s + "\n")

print(f"Done! Saved {len(stories)} stories to cleaned_stories.txt")
