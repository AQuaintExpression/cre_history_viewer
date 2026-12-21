import re
import shutil
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd


INPUT_FILE = "ESMAD7CB03-20261218-151846.txt"
OUTPUT_DIR = "results"


class ConfigParser:
    def __init__(self):
        self.nodes = []
        self.stack = []
        self.counter = 0

    def parse(self, text):
        self.nodes = []
        self.stack = []
        self.counter = 0

        lines = text.splitlines()
        i = 0

        while i < len(lines):
            line = lines[i].strip()
            i += 1

            if not line:
                continue

            # Closing object
            if line == "}":
                if not self.stack:
                    raise ValueError(f"Unexpected closing brace at line {i}")
                self.stack.pop()
                continue

            # Opening object
            if line.endswith("{") and "=" not in line:
                self._open_object(line[:-1].strip())
                continue

            # Attribute
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()

                # Multiline CLOB
                if value.startswith("<CLOB>"):
                    while "</CLOB>" not in value:
                        if i >= len(lines):
                            raise ValueError(f"Unclosed CLOB at line {i}")
                        value += "\n" + lines[i]
                        i += 1

                    value = value.replace("<CLOB>", "", 1)
                    value = value.rsplit("</CLOB>", 1)[0]
                else:
                    value = self._clean_value(value)

                self._add_attribute(key, value)
                continue

            # Standalone attribute
            self._add_attribute(line, True)

        if self.stack:
            raise ValueError("Unclosed configuration blocks")

        return self.nodes

    def _open_object(self, header):
        parts = header.split(maxsplit=1)

        object_type = parts[0]
        object_name = parts[1] if len(parts) > 1 else None

        parent = self.stack[-1] if self.stack else None

        self.counter += 1

        node = {
            "id": self.counter,
            "parent_id": parent["id"] if parent else None,
            "object_type": object_type,
            "object_name": object_name,
            "attributes": defaultdict(list),
            "children": [],
        }

        if parent:
            parent["children"].append(node)

        self.nodes.append(node)
        self.stack.append(node)

    def _add_attribute(self, key, value):
        if not self.stack:
            return

        self.stack[-1]["attributes"][key].append(value)

    @staticmethod
    def _clean_value(value):
        if value.startswith('"') and value.endswith('"'):
            return value[1:-1]
        return value


def normalize_type(object_type):
    """
    Extract base object type.

    Examples:
        type::SERVER -> type
        mode::unidirectional::send -> mode
        view::table::composite -> view
    """
    return object_type.split("::")[0]


def get_object_path(node, lookup):
    parts = []

    current = node

    while current:
        label = current["object_type"]

        if current["object_name"]:
            label += f" {current['object_name']}"

        parts.insert(0, label)
        current = lookup.get(current["parent_id"])

    return "/".join(parts)


def identify_repeated_types(nodes):
    """
    Identify object types that occur multiple times
    under the same parent anywhere in the configuration.

    These types become separate DataFrames.
    """

    repeated_types = set()

    for node in nodes:
        counts = Counter(
            normalize_type(child["object_type"])
            for child in node["children"]
        )

        for object_type, count in counts.items():
            if count > 1:
                repeated_types.add(object_type)

    return repeated_types


def flatten_attributes(node, prefix=""):
    """
    Flatten attributes belonging to one object.
    """

    result = {}

    for key, values in node["attributes"].items():
        column = f"{prefix}{key}"

        if len(values) == 1:
            result[column] = values[0]
        else:
            for index, value in enumerate(values, start=1):
                result[f"{column}_{index}"] = value

    return result


def build_dataframes(nodes):
    """
    Rules:
      1. Repeated object types -> separate DataFrames.
      2. Single nested objects -> flattened into parent.
      3. Named objects -> separate DataFrames.
      4. Parent-child relationships are preserved.
    """

    lookup = {node["id"]: node for node in nodes}

    repeated_types = identify_repeated_types(nodes)

    grouped_rows = defaultdict(list)

    def process_node(node, parent_context=None):
        parent_context = parent_context or {}

        object_type = normalize_type(node["object_type"])

        row = {
            "id": node["id"],
            "parent_id": node["parent_id"],
            "object_name": node["object_name"],
            "object_variant": node["object_type"],
            "path": get_object_path(node, lookup),
        }

        row.update(parent_context)
        row.update(flatten_attributes(node))

        # Count child types
        child_counts = Counter(
            normalize_type(child["object_type"])
            for child in node["children"]
        )

        separate_children = []

        for child in node["children"]:
            child_type = normalize_type(child["object_type"])

            should_separate = (
                child_type in repeated_types
                or child_counts[child_type] > 1
                or child["object_name"] is not None
            )

            if should_separate:
                separate_children.append(child)
                continue

            # Flatten single child into parent
            prefix = child["object_type"] + "."

            def flatten_child(current, prefix):
                row.update(flatten_attributes(current, prefix))

                nested_counts = Counter(
                    normalize_type(c["object_type"])
                    for c in current["children"]
                )

                for nested in current["children"]:
                    nested_type = normalize_type(nested["object_type"])

                    nested_separate = (
                        nested_type in repeated_types
                        or nested_counts[nested_type] > 1
                        or nested["object_name"] is not None
                    )

                    if nested_separate:
                        separate_children.append(nested)
                    else:
                        flatten_child(
                            nested,
                            prefix + nested["object_type"] + "."
                        )

            flatten_child(child, prefix)

        grouped_rows[object_type].append(row)

        # Process separate child objects
        for child in separate_children:
            context = {
                "parent_object_name": node["object_name"],
                "parent_object_type": object_type,
            }

            process_node(child, context)

    roots = [
        node for node in nodes
        if node["parent_id"] is None
    ]

    for root in roots:
        process_node(root)

    dataframes = {}

    for object_type, rows in grouped_rows.items():
        dataframes[object_type] = pd.DataFrame(rows)

    return dataframes


def export_dataframes(dataframes, output_dir=OUTPUT_DIR):
    output_path = Path(output_dir)

    # Clear previous CSV results
    output_path.mkdir(parents=True, exist_ok=True)

    for file in output_path.glob("*.csv"):
        file.unlink()

    for object_type, df in sorted(dataframes.items()):

        filename = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            object_type
        )

        file_path = output_path / f"{filename}.csv"

        df.to_csv(
            file_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"{filename}.csv -> "
            f"{len(df)} rows, "
            f"{len(df.columns)} columns"
        )


def parse_config_file(file_path, output_dir=OUTPUT_DIR):

    text = Path(file_path).read_text(encoding="utf-8-sig")

    parser = ConfigParser()
    nodes = parser.parse(text)

    dataframes = build_dataframes(nodes)

    export_dataframes(dataframes, output_dir)

    return dataframes


if __name__ == "__main__":

    dataframes = parse_config_file(INPUT_FILE)

    print(f"\nCreated {len(dataframes)} DataFrames.")
    print(f"CSV files saved in: {OUTPUT_DIR}/")

    # Example access
    if "user" in dataframes:
        print("\nUsers:")
        print(dataframes["user"].head())

    if "alarm_override" in dataframes:
        print("\nAlarm overrides:")
        print(dataframes["alarm_override"].head())