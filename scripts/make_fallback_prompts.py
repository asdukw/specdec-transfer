"""Create a self-contained fallback prompt set for offline runs."""

from __future__ import annotations

import json
from pathlib import Path


CODE_TASKS = [
    ("sum_even_numbers", "returns the sum of all even integers in a list"),
    ("count_vowels", "counts the vowels in a string, case-insensitively"),
    ("reverse_words", "reverses the order of words in a sentence"),
    ("merge_intervals", "merges overlapping closed intervals"),
    ("is_palindrome", "checks whether a string is a palindrome ignoring punctuation and case"),
    ("binary_search", "returns the index of a target in a sorted list, or -1"),
    ("flatten", "flattens one level of nesting in a list"),
    ("chunk", "splits a list into consecutive chunks of size n"),
    ("most_common", "returns the most common element in a list"),
    ("dedupe", "removes duplicates from a list while preserving order"),
    ("word_frequency", "counts word frequencies in a string"),
    ("caesar", "applies a Caesar shift to a string"),
    ("is_anagram", "checks whether two strings are anagrams"),
    ("gcd", "computes the greatest common divisor of two integers"),
    ("lcm", "computes the least common multiple of two integers"),
    ("prime_factors", "returns the prime factors of a positive integer"),
    ("transpose", "transposes a rectangular matrix"),
    ("matrix_multiply", "multiplies two compatible matrices"),
    ("run_length_encode", "run-length encodes a string"),
    ("run_length_decode", "decodes a run-length encoded string"),
    ("fibonacci", "returns the first n Fibonacci numbers"),
    ("factorial", "returns n factorial for a non-negative integer"),
    ("is_prime", "checks whether an integer is prime"),
    ("longest_common_prefix", "returns the longest common prefix of a list of strings"),
    ("group_anagrams", "groups strings that are anagrams of each other"),
    ("two_sum", "returns indices of two numbers that add up to a target"),
    ("max_subarray", "returns the maximum subarray sum"),
    ("rotate_list", "rotates a list right by k positions"),
    ("parse_csv_line", "parses a CSV line with quoted fields"),
    ("top_k", "returns the k largest elements in descending order"),
    ("is_balanced", "checks whether brackets in a string are balanced"),
    ("decimal_to_binary", "converts a non-negative integer to a binary string"),
    ("binary_to_decimal", "converts a binary string to an integer"),
    ("sort_by_key", "sorts a list of dictionaries by a given key"),
    ("validate_email", "performs a simple email format check"),
    ("slugify", "converts a title to a URL slug"),
    ("levenshtein", "computes the edit distance between two strings"),
    ("knapsack", "solves the 0/1 knapsack problem"),
    ("dijkstra", "returns shortest distances from a source in a weighted graph"),
    ("lru_cache", "implements a fixed-capacity LRU cache"),
]


MATH_TEMPLATES = [
    "A shop sells notebooks for ${a} each and pens for ${b} each. Maya buys {n} notebooks and {m} pens. How much does she pay in total?",
    "A train travels {a} km per hour for {n} hours, then {b} km per hour for {m} hours. How far does it travel?",
    "A tank holds {a} litres. It is {p}% full. How many more litres are needed to fill it?",
    "A rectangle has length {a} cm and width {b} cm. What is its area and perimeter?",
    "A worker earns ${a} per day and works {n} days. After spending ${b}, how much is left?",
    "A class has {n} students. {p}% walk to school. How many students do not walk?",
    "A recipe uses {a} grams of flour for {n} servings. How much flour is needed for {m} servings?",
    "A car uses {a} litres of fuel per 100 km. How much fuel does a {d} km trip use?",
    "A sum of money grows by {p}% each year. If it starts at ${a}, what is it after 2 years?",
    "A bag has {a} red and {b} blue balls. What is the probability of drawing a red ball?",
    "A cyclist rides {a} km in {n} hours. What is the average speed?",
    "A product costs ${a}. It is discounted by {p}%. What is the sale price?",
    "A farmer has {a} apples and sells {p}% of them. How many apples remain?",
    "A pipe fills a tank at {a} litres per minute. How long does it take to fill {b} litres?",
    "A sequence starts at {a} and increases by {b} each term. What is the 10th term?",
    "A triangle has base {a} cm and height {b} cm. What is its area?",
    "A student scores {a}, {b}, and {c} on three tests. What is the average score?",
    "A hotel has {n} rooms and {p}% are occupied. How many rooms are free?",
    "A phone plan costs ${a} per month plus ${b} per GB. How much does {n} GB cost?",
    "A pool is {a} m long and {b} m wide. How many square metres of tiles are needed?",
    "A baker makes {n} cookies and packs them in boxes of {m}. How many full boxes?",
    "A bus travels {a} km in {n} minutes. How far in {m} minutes at the same speed?",
    "A savings account earns {p}% simple interest per year. How much interest on ${a} after 3 years?",
    "A garden is {a} m by {b} m. A path of width {c} m runs around it. What is the path area?",
    "A team wins {a} of its first {n} games. How many of the next {m} games must it win to reach {p}%?",
    "A jar contains {a} marbles. {b} are removed, then {c} are added. How many remain?",
    "A printer prints {a} pages per minute. How long for {n} pages?",
    "A water tank loses {p}% of its {a} litres per day. How much remains after 2 days?",
    "A taxi charges ${a} plus ${b} per km. What is the fare for {n} km?",
    "A library has {a} fiction and {b} non-fiction books. What fraction are fiction?",
    "A runner completes {n} laps of a {a} m track. How many kilometres?",
    "A mixture is {p}% sugar. How much sugar in {a} grams?",
    "A room is {a} m long, {b} m wide, and {c} m high. What is its volume?",
    "A shirt costs ${a}. A second shirt is {p}% off. What is the total?",
    "A train has {n} carriages with {m} seats each. How many seats?",
    "A student reads {a} pages per day. How many days for a {n}-page book?",
    "A pond has {a} fish. {p}% are removed. How many remain?",
    "A company's revenue is ${a}, costs are ${b}. What is the profit margin?",
    "A recipe needs {a} cups of milk for {n} pancakes. How much for {m} pancakes?",
    "A clock gains {a} seconds per hour. How much does it gain in {n} days?",
]


CHAT_PROMPTS = [
    "Explain the difference between a process and a thread to a first-year student.",
    "What should I look for when choosing a used laptop for programming?",
    "Give me a three-day plan to learn the basics of SQL.",
    "Why does my Wi-Fi slow down when many devices are connected?",
    "Compare renting and buying a bicycle in a small city.",
    "How can I make a weekly meal plan without spending too much time cooking?",
    "What is a reasonable way to start running if I have never run before?",
    "Explain why the sky is blue without using equations.",
    "What are the trade-offs between a monorepo and many small repositories?",
    "How do I politely decline a meeting invitation?",
    "What makes a good research poster?",
    "How can I tell whether a news article is reliable?",
    "Explain the difference between latency and throughput with a simple example.",
    "What should a student do in the first week of an internship?",
    "How do noise-cancelling headphones work?",
    "Give me a checklist for moving to a new apartment.",
    "Why do some programming languages feel faster than others?",
    "How can I improve my sleep schedule without medication?",
    "What is the difference between a stock and a bond?",
    "How should I prepare for a technical interview in two weeks?",
    "Explain the idea of a cache to someone who is not a programmer.",
    "What are the pros and cons of learning Go before Rust?",
    "How can I keep my desk organized when I have too many cables?",
    "What is a good way to ask for feedback on a project?",
    "Explain why recycling rules differ between cities.",
    "How do I choose between two job offers?",
    "What is the difference between machine learning and statistics?",
    "How can a small team run effective code reviews?",
    "What should I pack for a week-long hiking trip?",
    "Explain how a refrigerator keeps food cold.",
    "How can I stop procrastinating on a long writing task?",
    "What are the main causes of traffic congestion in cities?",
    "How do I write a good README for an open-source project?",
    "What is the difference between a virus and a bacterium?",
    "How can I make my apartment quieter?",
    "Why do some songs get stuck in your head?",
    "What is a reasonable budget for a first apartment?",
    "How do I explain a technical idea to a non-technical manager?",
    "What are the benefits of journaling?",
    "How can I decide whether to rewrite or refactor legacy code?",
]


WRITING_PROMPTS = [
    "A student finds a door in the library that was not there yesterday.",
    "Write a scene set in a night market during a power cut.",
    "A robot writes letters for people who cannot find the right words.",
    "Two strangers miss the last train and decide to walk home together.",
    "A city where everyone can hear one honest thought per day.",
    "An old camera produces photographs of events that have not happened yet.",
    "A chef opens a restaurant that only serves food from childhood memories.",
    "A detective investigates a crime that has not been committed.",
    "A lighthouse keeper receives a message in a bottle addressed to her.",
    "A group of friends reunite after ten years and realize they remember the same day differently.",
    "Write a story that begins with a power outage and ends with a confession.",
    "A bookstore rearranges itself every night.",
    "A traveler arrives in a town where no one sleeps.",
    "A scientist discovers that her dreams are someone else's memories.",
    "A child builds a machine that translates the language of plants.",
    "Two rival chess players are trapped in an elevator.",
    "A letter arrives fifty years after it was sent.",
    "A musician can only play songs that nobody has heard before.",
    "A city council votes to remove all the clocks.",
    "A gardener grows a plant that repeats conversations it overhears.",
    "Write a scene about saying goodbye at an airport.",
    "A student discovers a secret room behind a vending machine.",
    "A couple adopts a dog that remembers its previous owner.",
    "A programmer finds a bug that only appears when someone lies.",
    "A teacher receives an anonymous note every Monday.",
    "A village celebrates a holiday that no one can explain.",
    "A painter loses the ability to see color but becomes famous.",
    "A train passenger realizes everyone else is reading the same book.",
    "A librarian finds a book that describes the reader's future.",
    "A family inherits a house that is smaller on the inside.",
    "A journalist interviews a person who claims to be from the future.",
    "A student wakes up and can understand every language for one day.",
    "A shop sells memories by the hour.",
    "A pilot lands a plane in a city that is not on any map.",
    "A composer writes a symphony that only animals can hear.",
    "A neighbor returns a borrowed object after twenty years.",
    "A child's imaginary friend starts leaving footprints.",
    "A couple finds a message in their new apartment wall.",
    "A scientist invents a pill that removes one regret.",
    "A town's clocks stop at the same moment every day.",
]


def _rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name, description in CODE_TASKS:
        rows.append(
            {
                "domain": "code",
                "text": (
                    f"Write a Python function `{name}` that {description}. "
                    "Include a docstring and return the result."
                ),
            }
        )
    for idx, template in enumerate(MATH_TEMPLATES):
        values = {
            "a": 3 + idx % 17,
            "b": 2 + idx % 11,
            "n": 2 + idx % 9,
            "m": 3 + idx % 7,
            "p": 10 + (idx * 5) % 70,
            "d": 50 + idx * 7,
            "c": 4 + idx % 6,
        }
        rows.append({"domain": "math", "text": template.format(**values)})
    for prompt in CHAT_PROMPTS:
        rows.append({"domain": "chat", "text": prompt})
    for prompt in WRITING_PROMPTS:
        rows.append({"domain": "writing", "text": prompt})
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "fallback_prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = _rows()
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["domain"]] = counts.get(row["domain"], 0) + 1
    print(f"wrote {len(rows)} prompts to {out}: {counts}")


if __name__ == "__main__":
    main()
