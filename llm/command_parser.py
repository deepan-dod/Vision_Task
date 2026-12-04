import re

from llm.ollama_client import OllamaClient


class CommandParser:

    def __init__(self):

        self.client = OllamaClient()

    def parse(self, command):

        prompt = f"""
You are the command parser for a computer vision system.

The system understands commands where a person wants to move
an object to a named destination.

Extract:

action
object
destination

The action must be:

place

Return ONLY:

action: place
object: <object>
destination: <destination>

Examples:

Take the phone and place it on B

action: place
object: phone
destination: B

Put the pen in A

action: place
object: pen
destination: A

Move the book to B

action: place
object: book
destination: B

Do not provide explanations.

User command:
{command}
"""

        response = self.client.generate(prompt)

        return self._extract(response)

    def _extract(self, response):

        action = re.search(
            r"action\s*:\s*(.+)",
            response,
            re.IGNORECASE
        )

        object_name = re.search(
            r"object\s*:\s*(.+)",
            response,
            re.IGNORECASE
        )

        destination = re.search(
            r"destination\s*:\s*(.+)",
            response,
            re.IGNORECASE
        )

        if not action:
            raise ValueError(
                f"Could not extract action.\nQwen response:\n{response}"
            )

        if not object_name:
            raise ValueError(
                f"Could not extract object.\nQwen response:\n{response}"
            )

        if not destination:
            raise ValueError(
                f"Could not extract destination.\nQwen response:\n{response}"
            )

        return {
            "action": action.group(1).strip().lower(),
            "object": object_name.group(1).strip().lower(),
            "destination": destination.group(1).strip().upper()
        }