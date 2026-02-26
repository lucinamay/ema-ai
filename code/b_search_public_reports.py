"""
Scans documents for keywords, saving all match info to a file.
Copies all matched documents with keywords highlighted to a separate folder
to use for manual inspection.

Note:
    currently optimised for two-word searches with respect to cross-page/line
    searches with the direct PDF search+highlighting. More-word keywords should
    be searched from markdown formats, for now.
    Keep an eye on github.com/lucinamay/ema-tools for more robust general-use
    implementations
"""
import re, logging, sys, shutil
from pathlib import Path
from typing import Generator
from subprocess import run

import pymupdf4llm
import pymupdf
import numpy as np
import pandas as pd
from tqdm import tqdm

# AI-related semantic categories
AI_CATEGORIES = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "neural network",  # can be a false positive
    "supervised learning",
    "unsupervised learning",
    "reinforcement learning",
    "transfer learning",
    "computer vision",
    "language processing",
    "language model",
    "transformer",
    "random forest",
    "gradient boosting",
    "support vector",
    # "model based", # too generic
    "ai based",
    "ml based",
    "dl based",
    "llm based",
    "cnn based",
    "rnn based",
    "gnn based",
    "svm based",
    "nlp based",
    "ai model",
    "ml model",
    "dl model",
    "llm model",
    "cnn model",
    "rnn model",
    "gnn model",
    "svm model",
    "nlp model",
    # plurals
    "language models",
    "neural networks",
    "transformers",
    "random forests",
    "ml models",
    "ai models",
    "dl models",
    # "ai",  # can be a false positive
    # "ml",  # can be a false positive
    # "dl",  # can be a false positive
    # "llm", # can be a false positive
    # "cnn",  # can be a false positive
    # "rnn",  # can be a false positive
    # "svm",  # can be a false positive
]




class DocScan:
    """Scan a PDF document for AI-related keywords."""

    def __init__(self, file_path):
        self.file_path = file_path
        self.text_path = (
            file_path.parent.parent / "text" / file_path.with_suffix(".md").name
        )
        if self.text_path.exists():
            with open(self.text_path) as f:
                self.text = f.read()
        else:
            try:
                self.text = "\n".join(
                    [page.get_text() for page in pymupdf.open(self.file_path)]
                )
            except Exception as e:
                logging.warning(
                    f"Text file {self.text_path} does not exist"
                    f" and {self.file_path} cannot be opened: {e}"
                )
                self.text = ""


    @property
    def lines(self):
        return tuple([x.strip() for x in self.text.lower().split("\n")])

    @property
    def non_empty_lines(self) -> tuple:
        return tuple((i, line) for i, line in enumerate(self.lines) if line)

    @property
    def page_lineno(self) -> tuple:
        """Return the start and end line numbers for each page."""
        return np.array(
            [0] + [i for i, line in enumerate(self.lines) if line == "-----"], dtype=int
        )

    def lineno2pageno(self, line_no: int) -> int:
        return np.max(np.where(self.page_lineno <= line_no)[0][-1])

    def surrounding(self, line_no: int, n=2) -> np.array:
        idx = np.where(np.array(self.non_empty_lines)[:, 0] == str(line_no))[0][0]
        return np.array(self.non_empty_lines)[
            max(0, idx - n) : min(len(self.lines), idx + n + 1), 1
        ]

    def _headings(self) -> Generator:
        for i, line in self.self.non_empty_lines:
            match = re.match(r"^[#\*]{0,}\s{0,}(\d+(\.\d+)*)\s+([\w\s\*]*)$", line)
            if match:
                yield i, match.groups()

    def _exact_match(self, keywords=AI_CATEGORIES) -> Generator:
        for i, line in self.non_empty_lines:
            for keyword in keywords:
                if re.search(rf"(?:^|\s){keyword}(?:\s|\.|[^\w]|$)", line):
                    print(f"Found {keyword} in line {i}: {line}")
                    yield i, keyword
                # multi-word keywords spanning multiple lines
                elif " " in keyword:
                    kw1, kw2 = keyword.split()[:2]  # will only be max 2 words
                    if kw1 == line.split()[-1]:
                        if any(
                            [
                                kw2 == nl.split()[0]
                                for nl in self.lines[i + 1 : i + 5]
                                if nl
                            ]
                        ):
                            print(f"Found {keyword} in line {i}: {line}")
                            yield i, keyword

    def explicit_ai_mentions(self, keywords=AI_CATEGORIES) -> list:
        keywords = list(set(keywords + [x.replace(" ", "-") for x in keywords]))
        df = pd.DataFrame(self._exact_match(keywords), columns=["line_no", "keyword"])
        df["page_no"] = [self.lineno2pageno(i) for i in df["line_no"]]
        df["surrounding_text"] = [
            # self.non_empty_lines[i - 1 : i + 2] for i in df["line_no"]
            self.surrounding(i)
            for i in df["line_no"]
        ]
        return df

    @staticmethod
    def to_markdown(file_path):
        if isinstance(file_path, Path):
            file_path = str(file_path)
        if file_path.endswith(".md"):
            with open(file_path, "r") as f:
                return f.read()
        try:
            return pymupdf4llm.to_markdown(file_path)
        except RuntimeError as e:
            logging.warning(f"Error converting {file_path} to markdown: {e}")
            return ""

    def get_keywords_index_for_manual(self, keywords=AI_CATEGORIES) -> Generator:
        """gets keywords and their location in the document for manual annotation.

        arguments:
            keywords: list of keywords to search for in the document.
        returns:
            generator of tuples (keyword, page number) for each keyword found.

        """

        # # replace all whitespace with a single space
        # full_text = re.sub(r"\s+", " ", " ".join(self.lines)).lower()
        # for keyword in keywords:
        # if keyword in full_text:  # quicker to run this as first filter
        #     if re.search(rf"[^\w]{keyword}[^\w]", full_text):
        #         yield keyword, full_text.index(keyword)
        #         continue  # only once to save time
        #      # manual search through all occurrences anyway.
        try:
            pdf = pymupdf.open(self.file_path)
            # yield "", -1  # yield empty keyword for the first page
        except Exception as e:
            logging.error(f"Error opening PDF {self.file_path}: {e}")
            yield "", -1  # yield empty keyword for the first page
            # @TODO: check if this runs well with return
            return

        for i, pdf_page in enumerate(pdf):
            try:
                for keyword in keywords:
                    if pdf_page.search_for(keyword):
                        yield keyword, i
                        continue
            except Exception as e:
                logging.error(f"Error searching ({keyword}) in {self.file_path}: {e}")
                break
        pdf.close()


def copy_pdfs_for_manual_annotation(matches_df, pdf_folder, output_folder):
    """Copy the PDFs for with matches for further manual annotation."""
    for _, row in matches_df.iterrows():
        filename = row["filename"]
        filepath = pdf_folder / filename
        if not filepath.exists():
            logging.warning(f"Could not copy because {filepath} does not exist.")
            continue
        shutil.copy(filepath, output_folder / filename)


def main():

    root = Path(__file__).parent.parent
    pdf_folder = root / "pdfs"
    metadata_path = root / "data" / "docs.csv"
    metadata = pd.read_csv(metadata_path)
    output_folder = root / "output"
    output_folder.mkdir(exist_ok=True, parents=True)

    # define the root directory and paths
    logging.basicConfig(
        # filename=root / "scan.log",
        filename=root / "scan_separate.log",
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
    )
    manual_pdfs = []
    keywords = AI_CATEGORIES
    keywords = list(set(keywords + [x.replace(" ", "-") for x in keywords]))

    # get one pdf per group of identical files, i.e. for each unique document
    for _, doc_df in tqdm(metadata.groupby("filegroup")):
        filename = doc_df.iloc[0]["filename"]
        scan = DocScan(pdf_folder / filename)
        # add files, keywords and their location if keyword in the document
        found = [
            {"filename": filename, "keyword": kw, "index": idx}
            for kw, idx in scan.get_keywords_index_for_manual(keywords=keywords)
        ]
        manual_pdfs.extend(found)

        for scanning not for manual annotation
        outfile = output_folder / filename.replace(".pdf", ".csv")
        if outfile.exists:
            continue
        mentions = doc.explicit_ai_mentions()
        if mentions.empty:
            continue
        mentions.to_csv(outfile, index=False)
        print(mentions)

    # prepare for export
    manual_df = pd.DataFrame.from_records(manual_pdfs)
    logging.debug("manual_df:", manual_df.shape, manual_df.columns, manual_df.head())
    logging.info("aggregating keywords for each file")
    manual_df = manual_df.drop_duplicates(subset=["filename"], keep="first")
    logging.debug("manual_df", manual_df.shape, manual_df.columns, manual_df.head())
    all_kws = manual_df.groupby("filename").agg(list)["keyword"].to_dict()
    manual_df["keyword"] = manual_df["filename"].map(all_kws)
    manual_df.to_csv(root / "data" / "manual_annotation.csv", index=False)

    manual_df = pd.read_csv(root / "data" / "manual_annotation.csv")
    copy_pdfs_for_manual_annotation(
        matches_df=manual_df,
        pdf_folder=pdf_folder,
        output_folder=output_folder / "manual_annotation_pdfs",
    )


if __name__ == "__main__":
    main()
