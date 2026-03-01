# agent/planning/plan_parser.py

import json

class PlanParser:

    def parse(self, plan_text):

        try:
            data = json.loads(plan_text)
            return data.get("steps", [])
        except:
            return []
