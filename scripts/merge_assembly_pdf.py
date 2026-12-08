"""Combine one finished 300 dpi A4 assembly JPG per model into a print PDF."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen.canvas import Canvas

from assembly import parse_model_name
from run import publish

PAGE_SIZE = landscape(A4)
IMAGE_SIZE = (3508, 2481)


def model_page(value):
    code, separator, path = value.partition("=")
    if not separator or not path:
        raise argparse.ArgumentTypeError("Use MODEL=path/to/assembly.jpg.")
    return parse_model_name(code), Path(path).expanduser().resolve()


def check_pdf(pdf, pages):
    reader = PdfReader(pdf)
    if len(reader.pages) != len(pages):
        raise ValueError("PDF page count differs from the number of models.")
    bookmarks = [(item.title, reader.get_destination_page_number(item)) for item in reader.outline]
    if bookmarks != [(code, idx) for idx, (code, _) in enumerate(pages)]:
        raise ValueError("PDF model bookmarks differ from the requested page order.")
    width, height = PAGE_SIZE
    for page, (code, source) in zip(reader.pages, pages):
        if abs(float(page.mediabox.width)-width) > .01 or abs(float(page.mediabox.height)-height) > .01:
            raise ValueError(f"{code}: PDF page is not landscape A4.")
        objects = page["/Resources"]["/XObject"]
        if len(objects) != 1:
            raise ValueError(f"{code}: expected exactly one assembly image.")
        image = next(iter(objects.values())).get_object()
        if "/DCTDecode" not in image["/Filter"] or sha256(image.get_data()).digest() != sha256(source.read_bytes()).digest():
            raise ValueError(f"{code}: embedded JPEG differs from the source.")
        operations = page.get_contents().operations
        draws = [i for i, (_, op) in enumerate(operations) if op == b"Do"]
        if len(draws) != 1 or operations[draws[0]-1][1] != b"cm":
            raise ValueError(f"{code}: expected a single image placement.")
        a,b,c,d,x,y = map(float, operations[draws[0]-1][0])
        if (b or c or min(x,y) < -.002 or abs(a-width) > .4 or abs(d-height) > .4
                or abs(2*x+a-width) > .01 or abs(2*y+d-height) > .01):
            raise ValueError(f"{code}: image is not centered and fitted at A4 size.")


def merge(pages, output):
    if output.suffix.lower() != ".pdf" or not output.parent.is_dir() or output.exists():
        raise ValueError("Choose a new .pdf path in an existing directory.")
    if len({code for code, _ in pages}) != len(pages):
        raise ValueError("Supply exactly one image per model. Reflow any multi-page model before merging.")
    if len({path for _, path in pages}) != len(pages):
        raise ValueError("An image was supplied for more than one model.")
    pages = sorted(pages)
    for code, path in pages:
        with Image.open(path) as im:
            if (im.format, im.mode, im.size, im.info.get("dpi")) != ("JPEG", "L", IMAGE_SIZE, (300, 300)):
                raise ValueError(f"{code}: expected a 3508×2481 grayscale JPEG at 300 dpi: {path}")
            im.verify()

    with TemporaryDirectory(prefix="codex-assembly-print-") as work:
        pdf = Path(work)/"assembly.pdf"
        canvas = Canvas(str(pdf), pagesize=PAGE_SIZE, pageCompression=1)
        canvas.setTitle(output.stem)
        for code, path in pages:
            canvas.bookmarkPage(code)
            canvas.addOutlineEntry(code, code)
            canvas.drawImage(str(path), 0, 0, *PAGE_SIZE, preserveAspectRatio=True, anchor="c")
            canvas.showPage()
        canvas.save()
        check_pdf(pdf, pages)
        publish([(pdf, output)])
    print(f"{len(pages)} models, {len(pages)} landscape A4 pages: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New PDF path")
    parser.add_argument("pages", nargs="+", type=model_page, metavar="MODEL=JPEG",
                        help="One assembly JPG for each model, sorted by model code in the PDF")
    args = parser.parse_args()
    try:
        merge(args.pages, args.output.expanduser().resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"PDF merge failed: {exc}\n")


if __name__ == "__main__":
    main()
