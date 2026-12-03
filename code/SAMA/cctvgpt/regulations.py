"""Import the supplied regulation catalog without claiming independent legal verification."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def worksheet(path):
    with zipfile.ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [''.join(item.itertext()) for item in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        rows = []
        for row in sheet.findall('.//s:sheetData/s:row', NS):
            values = [''] * 5
            for cell in row.findall('s:c', NS):
                column = re.match('[A-Z]+', cell.attrib['r'])[0]
                if len(column) != 1 or not 'A' <= column <= 'E':
                    continue
                value = cell.find('s:v', NS)
                if cell.attrib.get('t') == 'inlineStr':
                    text = ''.join(cell.find('s:is', NS).itertext())
                elif cell.attrib.get('t') == 's':
                    text = strings[int(value.text)]
                else:
                    text = value.text if value is not None else ''
                values[ord(column) - 65] = str(text).replace('\u200b', '').strip()
            rows.append(values)
        return rows


def normalize(text):
    return re.sub(r'[^\w]+', '', text.casefold())


def sync_catalog(connection, path):
    if not path.is_file():
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if connection.execute('SELECT 1 FROM catalog_imports WHERE sha256=?', (digest,)).fetchone():
        return
    rules = {normalize(row['name_en']): row['id'] for row in connection.execute('SELECT id,name_en FROM rules')}
    updates = []
    for name, arabic, fine, points, impound in worksheet(path)[1:]:
        if not name:
            continue
        if normalize(name) not in rules:
            raise ValueError('Unmapped catalog category: ' + name)
        def number(value, missing):
            found = re.search(r'\d[\d,]*', value)
            return found[0].replace(',', '') if found else missing
        updates.append((arabic, number(fine, 'Not applicable'), number(points, '0'),
            'None' if impound.casefold() == 'none' else impound,
            'User-provided Annotations/Violations.xlsx; official source verification not supplied', rules[normalize(name)]))
    if len({row[-1] for row in updates}) != 20:
        raise ValueError('Expected one catalog row for each of the 20 project categories.')
    connection.executemany('UPDATE rules SET name_ar=?,fine=?,black_points=?,impoundment=?,source_title=? WHERE id=?', updates)
    connection.execute('INSERT INTO catalog_imports(sha256,source,imported_at,rows) VALUES(?,?,?,?)',
        (digest, str(path), datetime.now(timezone.utc).isoformat(), len(updates)))


def catalog_status(connection):
    row = connection.execute('SELECT source,sha256,imported_at,rows FROM catalog_imports ORDER BY imported_at DESC LIMIT 1').fetchone()
    return dict(available=bool(row), verified=False, **(dict(row) if row else {}))
