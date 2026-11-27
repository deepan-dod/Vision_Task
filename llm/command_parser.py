
import json
import re


class CommandParser:

    def __init__(self, ollama):
        self.ollama = ollama

    def parse(self, command):

        prompt = f"""
You are a task command parser.

Extract the following fields from the user's command:
- action
- object
- destination

Return ONLY valid JSON.

Example:
Command: Take the phone and place it on A.

Output:
{{
    "action": "place",
    "object": "phone",
    "destination": "A"
}}

User command: {command}
"""

        response = self.ollama.generate(prompt)

        # Extract JSON if the model adds extra text.
        match = re.search(r"\{.*\}", response, re.DOTALL)

        if not match:
            raise ValueError("Qwen did not return valid JSON.")

        data = json.loads(match.group())

        action = str(data.get("action", "")).strip().lower()
        object_name = str(data.get("object", "")).strip()
        destination = str(data.get("destination", "")).strip().upper()

        if action != "place":
            raise ValueError("Only the place action is supported.")

        if not object_name or not destination:
            raise ValueError("Object or destination is missing.")

        return {
            "action": action,
            "object": object_name,
            "destination": destination
        }
