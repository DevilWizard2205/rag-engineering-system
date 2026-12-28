import re


class CitationExtractor:

    def extract(self, answer: str) -> list[int]:
        matches = re.findall(
            r"\[S([0-9]+)\]",
            answer,
        )

        return sorted(
            set(int(match) for match in matches)
        )