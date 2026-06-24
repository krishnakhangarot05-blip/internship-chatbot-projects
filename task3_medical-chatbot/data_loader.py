# data_loader.py — Reads and parses all MedQuAD XML files

import os
from lxml import etree

def parse_xml_file(filepath):
    """
    Parse a single XML file and extract QA pairs.
    Returns a list of dicts with question, answer, source.
    """
    qa_pairs = []

    try:
        tree = etree.parse(filepath)
        root = tree.getroot()

        # Find all QAPair elements in the file
        for qa in root.findall(".//QAPair"):

            # Extract question text
            question_el = qa.find("Question")
            answer_el = qa.find("Answer")

            # Skip if either is missing
            if question_el is None or answer_el is None:
                continue

            question_text = question_el.text
            answer_text = answer_el.text

            # Skip if text is empty
            if not question_text or not answer_text:
                continue

            question_text = question_text.strip()
            answer_text = answer_text.strip()

            # Skip very short answers (not useful)
            if len(answer_text) < 20:
                continue

            qa_pairs.append({
                "question": question_text,
                "answer": answer_text,
                "source": os.path.basename(os.path.dirname(filepath)),
                "qtype": question_el.get("qtype", "general")
            })

    except Exception as e:
        print(f"Error parsing {filepath}: {e}")

    return qa_pairs


def load_dataset(data_folder="data"):
    """
    Walk through all subfolders in data/ and parse every XML file.
    Returns the complete list of QA pairs.
    """
    all_qa_pairs = []
    file_count = 0

    print("Loading MedQuAD dataset...")

    for root_dir, subfolders, files in os.walk(data_folder):
        for filename in files:

            # Only process XML files
            if not filename.endswith(".xml"):
                continue

            filepath = os.path.join(root_dir, filename)
            pairs = parse_xml_file(filepath)
            all_qa_pairs.extend(pairs)
            file_count += 1

    print(f"✅ Loaded {len(all_qa_pairs)} QA pairs from {file_count} XML files")
    return all_qa_pairs


# Test it directly — only runs when you run this file directly
if __name__ == "__main__":
    data = load_dataset()

    if data:
        print("\n--- Sample QA Pair ---")
        print(f"Question: {data[0]['question']}")
        print(f"Answer:   {data[0]['answer'][:200]}...")
        print(f"Source:   {data[0]['source']}")
        print(f"Type:     {data[0]['qtype']}")