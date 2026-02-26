"""
Scrapes all public reports of interest:
- EPAR-like reports (all documents tagged 'EPAR' on the EMA homepage + additional tag name)
- Letters of Support
- Qualification Opinion
adjustable by adjusting json file (to which you could add any query url as you would get by empty ema_search_entity_is_document
and tag selections on the EMA document search page)

Note:
    was written for one project, for a more general-use package,
    keep an eye on updates in github.com/lucinamay/ema-tools
"""
import os, filecmp, sys, re, os, json, time, logging, io
from functools import partial
from pathlib import Path
from typing import Sequence, Generator

import requests
import pymupdf4llm
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, element
from tqdm import tqdm

from helper import ChangeDirectory


class ResultPage:
    def __init__(self, html):
        self.html = html

    @classmethod
    def from_url(cls, url):
        return cls(cls.get_html(url))

    @classmethod
    def from_file(cls, file):
        return cls(cls.read_html(file))

    @staticmethod
    def get_html(url):
        response = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/70.0.3538.102 Safari/537.36 Edge/18.19582"
            },
        )
        return response.text

    @staticmethod
    def read_html(file):
        with open(file, "r") as f:
            return f.read()

    @property
    def results(self):
        return BeautifulSoup(self.html, "html.parser").find_all("div", class_="mt-4")

    # @property
    # def doc_dividers(self):
    #     return BeautifulSoup(self.html, "html.parser").find_all("div", class_="col")

    @property
    def last_page_num(self):
        # <li class="page-item pager__item"><a aria-label="Last" class="page-link" href="?sort_bef_combine=field_ema_computed_date_field_ASC&amp;f%5B0%5D=document_type%3AEPAR%20-%20Assessment%20report%20-%20Variation&amp;f%5B1%5D=ema_search_custom_entity_bundle%3Adocument&amp;f%5B2%5D=ema_search_entity_is_document%3ADocument&amp;f%5B3%5D=&amp;page=282"><svg class="bi icon--fluid"><use xlink:href="/themes/custom/ema_theme/resources/icons/ema-bcl-bootstrap-icons.svg#chevron-double-right"></use></svg></a></li>
        pager = BeautifulSoup(self.html, "html.parser").find("nav", class_="pager")
        if not pager:
            return 0
        for item_ in pager.find_all("li", class_="page-item"):
            label = item_.a["aria-label"]
            if label == "Last":
                return int(re.search(r"page=(\d+)", item_.a["href"]).group(1))
        return 0

    def get_docs_info(self, type_=None) -> Generator:
        # for res in (ResultItem(div) for div in self.doc_dividers):
        for res in (ResultItem(div) for div in self.results):
            yield {
                "document_type": type_,
                "title": res.title,
                "status": res.status,
                "ema_number": res.ema_number,
                "date_published": res.date_first_published,
                "date_updated": res.last_updated,
                "adopted": res.adopted_true,
                "language": res.language_and_stats[0],
                "size": res.language_and_stats[1],
                # "therapeutic_area": res.therapeutic_area, # never present
                "pdf_link": res.pdf_link,
            }


class ResultItem:
    def __init__(self, div):
        self.div = div
        self.title = div.find("p", class_="file-title").text

    @property
    def status(self):
        # <small class="file-metadata-row w-100 d-flex gap-2 flex-column flex-sm-row fw-normal text-muted">
        # <span class="value">Adopted</span></small>
        small = self.div.find("small", class_="file-metadata-row")
        if small and not small.find("span", class_="label"):
            return small.find("span", class_="value").text
        return None

    @property
    def ema_number(self):
        # get the ema number <small class="file-metadata-row w-100 d-flex gap-2 flex-column flex-sm-row reference-number fw-normal text-muted"><span class="label">Reference Number:  </span><span class="value">EMA/375172/2024</span></small>
        smalls = self.div.find_all("small", class_="file-metadata-row")
        for small in smalls:
            if (
                small
                and small.find("span", class_="label")
                and small.find("span", class_="label").text == "Reference Number:  "
            ):
                return small.find("span", class_="value").text
        return None

    @property
    def dates(self):
        times = self.div.find_all("time")
        if times:
            return [time.text for time in times]

    @property
    def date_first_published(self):
        # <small class="metadata-row first-published fw-normal text-muted"><strong class="label">First published:  </strong><span class="value"><time datetime="2013-04-29T00:00:00Z">29/04/2013</time></span></small>
        small = self.div.find("small", class_="first-published")
        if not small:
            return None
        value = small.find("span", class_="value")
        return value.text if value else None

    @property
    def last_updated(self):
        # <small class="metadata-row last-updated fw-normal text-muted"><strong class="label">Last updated:  </strong><span class="value"><time datetime="2024-10-23T00:00:00Z">23/10/2024</time></span></small>
        small = self.div.find("small", class_="last-updated")
        if not small:
            return None
        value = small.find("span", class_="value")
        return value.text if value else None

    @property
    def adopted_true(self):
        # <span class="value">Adopted</span>
        small = self.div.find("small", class_="file-metadata-row")
        if small and not small.find("span", class_="label"):
            return small.find("span", class_="value").text == "Adopted"
        return None

    @property
    def language_and_stats(self):
        # <p class="language-meta mb-1 fw-bold">English  (EN) <span class="fw-normal"> (1.92 MB - PDF)</span></p>
        p = self.div.find("p", class_="language-meta")
        if not p:
            return None, None
        language = p.text.split()[0]
        size = re.findall(r"\d+\.\d+ [A-Za-z]{2}", p.text)
        if size:
            return language, size[0]
        return language, None

    @property
    def therapeutic_area(self):
        # <p class="therapeutic-area mb-1 fw-bold">Oncology</p>
        p = self.div.find("p", class_="therapeutic-area")
        return p.text if p else None

    @property
    def pdf_link(self) -> str | None:
        # find a tag with href that has "pdf" in it
        a = self.div.find("a", href=re.compile("pdf"))
        if not a:
            return None
        href = a["href"]
        if href.startswith("http"):
            return href
        return f"https://www.ema.europa.eu{href}"


def queries():
    """all ema query urls have been filtered by "Include documents", then Type of content: Documents
    they are sorted by oldest first to ensure that the latest documents are obtained"""
    with open(Path(__file__).parent/ "doc_query.json", "r") as f:
        return json.load(f)


def _query_results(query_url) -> Generator:
    html = ResultPage.from_url(query_url)
    yield 1, html.results
    if html.last_page_num:
        for page in tqdm(range(1, html.last_page_num + 1), unit="html"):
            if page % 10 == 0:
                time.sleep(5)
            yield page + 1, ResultPage.from_url(f"{query_url}&page={page}").results

        html = ResultPage.from_url(query_url)  # re-fetch the current first page
        if html.last_page_num > page:
            for page in range(page, html.last_page_num + 1):
                yield page + 1, ResultPage.from_url(f"{query_url}&page={page}").results


def download_cropped_htmls(queries):
    logging.info(f"redownloading htmls {','.join(queries.keys())}")
    for name, query in queries.items():
        logging.info(f"getting {name} results")
        for page, html in _query_results(query):
            with open(f"{name}_{page}.html", "w") as f:
                f.write(str(html))


def read_results(result_types: list, html_folder="htmls"):
    entries = []
    for name in result_types:
        html_files = html_folder.glob(f"{name}*.html")
        # entries.extend(list(_yield_all_docs_info(html_files, type_=name)))
        for path in tqdm(html_files, unit="files"):
            for info in ResultPage.from_file(path).get_docs_info(name):
                if info["pdf_link"]:
                    entries.append(info)
                else:
                    logging.warning(f"no pdf link found for {info['title']} in html")
    return entries


def download_pdfs(urls: Sequence) -> None:
    urls_toget = [url for url in urls if url and url.split("/")[-1] not in os.listdir()]
    for i, url in tqdm(enumerate(urls_toget), total=len(urls_toget)):
        if not isinstance(url, str):
            continue
        response = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/70.0.3538.102 Safari/537.36 Edge/18.19582"
            },
        )
        # check if pdf is properly downloaded
        tries = 0
        while response.text.startswith("<html") and tries < 6:
            time.sleep(tries + 2)
            response = requests.get(url)
            tries += 1
        if tries == 6:
            logging.warning(f"Could not download {url}")
            continue

        # save pdf
        with open(url.split("/")[-1], "wb") as f:
            f.write(response.content)
        time.sleep(1)
        if i % 10 == 0:
            time.sleep(4)


def get_markdowns(pdf_folder: Path):
    # #4114 gets stuck # x+8917 error first time only
    md_folder = pdf_folder.parent / "text"
    # print(md_folder)
    md_files = tuple(file.stem for file in md_folder.glob("*.md"))
    files = tuple(
        file for file in pdf_folder.glob("*.pdf") if file.stem not in md_files
    )
    # print(len(files), files)
    for file in tqdm(files, total=len(files)):
        try:
            # md_text = pymupdf4llm.to_markdown(file, show_progress=False).split("\n\n")
            with open(md_folder / (f"{file.stem}.md"), "w") as f:
                f.write(pymupdf4llm.to_markdown(file, show_progress=False))
        except Exception as e:
            logging.warning(f"Not able to convert to .md: {e}")
            continue


def _mesh_dict():
    """adapted from https://caseolap.github.io/docs/mesh/mesh/"""
    data = requests.get(
        "https://nlmpubs.nlm.nih.gov/projects/mesh/2024/meshtrees/mtrees2024.bin"
    ).text.splitlines()

    tree = []
    for line in data:
        name_id = line.strip().split(";")
        tree.append({"name": name_id[0], "id": name_id[1]})

    df = pd.DataFrame.from_records(tree)
    assert df.shape[0] == df.id.nunique()
    return df


def _higher_ontology(term, df, l=2) -> list:
    """get higher ontology terms for a given term from the given tree dataframe, upto level l"""
    if not isinstance(term, str):
        return []
    higher_ids = set(
        [
            ".".join(id_.split(".")[:l])
            for id_ in df[df.name.str.contains(term, case=False, regex=False)].id
        ]
    )
    return df[df.id.isin(higher_ids)].name.unique().tolist()


def medicine_data(root_folder):
    raw_data_folder = root_folder / "raw_data"
    data_folder = root_folder / "data"
    url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"
    filename = url.split("/")[-1]
    content = requests.get(url).content

    # save excel
    with open(raw_data_folder / filename, "wb") as f:
        f.write(content)

    # sometimes cannot read, just rerun
    df = pd.read_excel(raw_data_folder / filename, skiprows=8)
    # df = pd.read_excel(io.BytesIO(content), skiprows=8)

    df.columns = (
        df.columns.str.lower()
        .str.replace(" / ", "_")
        .str.replace(" ", "_")
        .str.replace("(", "")
        .str.replace(")", "")
        .str.replace(":", "")
        .str.replace("\n", "_")
    )
    assert df.shape[0] == df["ema_product_number"].nunique(), "doubles"
    df.index = df["ema_product_number"]
    df = df.astype(
        {
            "name_of_medicine": "string",
            "therapeutic_area_mesh": "category",
            "category": "category",
            "medicine_status": "category",
            "pharmacotherapeutic_group_human": "category",
            "pharmacotherapeutic_group_veterinary": "category",
            "medicine_url": "string",
        }
    )
    date_cols = [col for col in df.columns if "date" in col]
    yesno_cols = [
        col for col in df.columns if set(df[col].dropna().unique()) <= {"Yes", "No"}
    ]
    df[date_cols] = df[date_cols].apply(
        lambda x: (pd.to_datetime(x, format="mixed", dayfirst=True))
    )
    to_true = lambda x: x == "Yes"
    df[yesno_cols] = df[yesno_cols].map(to_true, na_action="ignore")

    mesh = _mesh_dict()
    for l in range(1, 4):
        df[f"therapeutic_mesh_{l}"] = [
            _higher_ontology(x, mesh, l=l) for x in df.therapeutic_area_mesh
        ]

    df.to_csv(data_folder / "medicines.csv")
    return df


def _file_to_medicine(filename):
    if not isinstance(filename, str):
        return None
    return re.split(
        r"(?:-[hv]\w{0,3}-(?:c|a?\d+)-|-epar-|-psusa-|-orphan-|-product-|-medicine-|-summary-|-public-|-article-|-risk-|-procedural-|-withdrawal-)",
        filename,
    )[0]


def add_medicine_info(docs_df, medicine_df):
    docs_df["medicine"] = docs_df["filename"].apply(_file_to_medicine)
    docs_df[medicine_df.columns] = None  # initialise all columns

    # get medicines names as all parts of the medicines names
    # to connect with medicines_df if it has an intersection
    docs_med_set = [
        set((x.lower().split("-") if x else [])) for x in docs_df["medicine"]
    ]

    # docs_df["medicine_set"] = docs_df["medicine"].apply(
    #     lambda x: x.lower().split("-") if isinstance(x, str) else []
    # )

    medicine_df = medicine_df[~medicine_df["name_of_medicine"].isna()]
    medicine_df["name_set"] = medicine_df["name_of_medicine"].str.lower().str.split()

    # add medicine info if both df's medicine_set have a non-empty intersection
    # initialise all columns
    for i, docs_med in tqdm(enumerate(docs_med_set)):
        if not docs_med:
            continue
        for _, medicine_row in medicine_df.iterrows():
            if not medicine_row["name_set"]:
                continue
            if docs_med.intersection(set(medicine_row["name_set"])):
                for col in medicine_row.index:
                    if col in docs_df.columns:
                        docs_df.at[i, col] = medicine_row[col]
    return docs_df


def _unique_filegroups(filenames, folder=None):
    folder = Path.home() / "identifai" / "pdfs" if folder is None else folder
    folder.mkdir(exist_ok=True, parents=True)
    filelinks = [folder / filename for filename in filenames]
    filenames = np.array([file_.name for file_ in filelinks])

    unique = []
    done = np.zeros(len(filenames), dtype=bool)
    for i, file_ in enumerate(tqdm(filelinks, desc="Identifying file copies")):
        if not done[i]:
            dupl = ~done[i:] & [filecmp.cmp(file_, file2) for file2 in filelinks[i:]]
            done[i:] = done[i:] | dupl
            unique.append(filenames[i:][dupl].tolist())
    return unique


def _file_groupid(unique_groups):
    return {filename: i for i, group in enumerate(unique_groups) for filename in group}


def per_unique_doc(df, folder=None):
    # df["filename"] = df["pdf_link"].apply(lambda x: x.split("/")[-1])
    id_dict = _file_groupid(_unique_filegroups(df["filename"], folder))
    df["filegroup"] = df["filename"].map(id_dict)
    return df


def main():
    root = Path(__file__).parent.parent
    html_folder = root / "htmls"
    pdf_folder = root / "pdfs"
    data_folder = root / "data"
    raw_data_folder = root / "raw_data"
    for folder in [html_folder, pdf_folder, data_folder, raw_data_folder]:
        os.makedirs(folder, exist_ok=True)
    html_flag = False

    # set logging file to save all logs
    logging.basicConfig(
        filename=root / "scrape.log",
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
    )

    # get medicine data
    # medicines = medicine_data(root_folder=root)

    # download htmls
    with ChangeDirectory(html_folder):
        download_cropped_htmls(queries()) if html_flag else None
    # read results
    entries = read_results(queries().keys(), html_folder)
    docs = pd.DataFrame.from_records(entries)
    logging.info(f"{docs.pdf_link.isna().sum()} pdf links are missing")
    docs = docs.dropna(subset=["pdf_link"])
    docs["filename"] = docs["pdf_link"].apply(
        lambda x: x.split("/")[-1] if isinstance(x, str) else None
    )
    # docs = add_medicine_info(docs, medicines)
    docs = (
        docs.sort_values("date_updated", ascending=False)
        .drop_duplicates("filename")
        .sort_index()
    )
    docs.to_csv(data_folder / "docs.csv", index=False)

    docs = pd.read_csv(data_folder / "docs.csv")

    with ChangeDirectory(root / pdf_folder):
        download_pdfs(docs["pdf_link"].tolist())

    docs = per_unique_doc(docs, pdf_folder)
    docs.to_csv(data_folder / "docs.csv", index=False)

    get_markdowns(pdf_folder)


if __name__ == "__main__":
    main()
