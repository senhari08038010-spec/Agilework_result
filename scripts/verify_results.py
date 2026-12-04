#!/usr/bin/env python3
"""保存済み資料だけを読み，MSE・平均時間・配列容量を照合する。実機測定は行わない。"""
from pathlib import Path
import hashlib
import json
import math
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def ppm(path):
    words = ' '.join(line.split('#', 1)[0] for line in path.read_text().splitlines()).split()
    assert words[0] == 'P3', path
    width, height, maximum = map(int, words[1:4])
    pixels = list(map(int, words[4:]))
    assert maximum == 255 and len(pixels) == width * height * 3, path
    return width, height, pixels

def mse(reference, actual):
    assert reference[:2] == actual[:2]
    return sum((a-b)**2 for a,b in zip(reference[2],actual[2])) / len(reference[2])

def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-8), (a,b)

def spreadsheet_cells(path):
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            for item in ET.fromstring(archive.read('xl/sharedStrings.xml')):
                strings.append(''.join(item.itertext()))
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        cells = {}
        for cell in sheet.findall('.//m:c', ns):
            value = cell.find('m:v', ns)
            if value is not None:
                cells[cell.attrib['r']] = strings[int(value.text)] if cell.get('t') == 's' else float(value.text)
        return cells

def parameter_bytes(header, arrays):
    text = header.read_text()
    total = 0
    sizes = {'float': 4, 'uint8_t': 1, 'uint16_t': 2, 'uint32_t': 4}
    for name, metadata in arrays.items():
        match = re.search(r'\b(float|uint8_t|uint16_t|uint32_t)\s+' + re.escape(name)
                          + r'\s*\[\s*\d*\s*\]\s*=\s*\{([^}]*)\}', text, re.S)
        assert match, (header,name)
        count = len([x for x in match[2].split(',') if x.strip()])
        amount = count * sizes[match[1]]
        assert amount == metadata['bytes'], (header,name)
        total += amount
    return total

def main():
    manifest = load_json(ROOT/'検証/ファイル一覧.json')
    for item in manifest['files']:
        path = ROOT/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
    assert not any(p.suffix.lower() in {'.tex','.pdf'} for p in ROOT.rglob('*') if '.git' not in p.parts)
    reference = ppm(ROOT/'実験/MSE測定/reference_3x3.ppm')
    records = load_json(ROOT/'結果/照合記録.json')['measurement_records']
    assert len(records) == 24
    pairs = {}
    for expected in records:
        path = ROOT/expected['path']
        actual = load_json(path)
        assert actual['physical_measurement_performed'] and actual['measurement_complete']
        images = list(path.parent.glob('*.ppm'))
        assert len(images) == 1, path
        output = ppm(images[0])
        near(mse(reference,output),expected['mse'])
        near(mse(reference,output),actual['mse_rgb_0_255'])
        assert output[2] == expected['ppm']
        near(sum(s['elapsed_us'] for s in actual['sets'])/5000,expected['time'])
        near(sum(s['elapsed_us'] for s in actual['sets'])/5000,actual['mean_inference_us'])
        assert 'MEASUREMENT_COMPLETE' in (path.parent/'serial_measurement.txt').read_text()
        compression_root = path.parents[3]
        compression = load_json(compression_root/'compression_report.json')
        fmt = expected['fmt']
        size = parameter_bytes(compression_root/fmt/'model_parameters.h',compression['formats'][fmt]['arrays'])
        assert size == expected['size'] == int(actual['info']['parameter_bytes'])
        near(size/compression['dense_parameter_bytes']*100,expected['ratio'])
        assert actual['build']['static_ram_bytes'] == expected['ram']
        assert actual['build']['flash_bytes'] == expected['flash']
        pairs.setdefault((expected['n'],expected['t']),[]).append(output[2])
    assert len(pairs) == 12 and all(len(v)==2 and v[0]==v[1] for v in pairs.values())
    cells = spreadsheet_cells(ROOT/'実験/結果記録/初期実験結果.xlsx')
    early = []
    for n,row in [(40,12),(50,13),(60,14)]:
        value = mse(reference,ppm(ROOT/f'実験/train_python/学習/{n}_{n}/{n}_{n}.ppm'))
        assert round(value,2) == cells[f'K{row}']
        assert cells[f'I{row}'] == 4*(n*n+8*n+3)
        early.append({'n':n,'mse':value,'time_from_excel':cells[f'L{row}']})
    failures = sorted(ROOT.glob('実験/train_python/学習/*/compressed_*/measurements/*/coo/memory_error.json'))
    assert len(failures)==3
    for path in failures:
        failure=load_json(path)
        assert failure['failed_format']=='coo'
        assert not failure['physical_measurement_performed_for_failed_format']
        assert not (path.parent.parent/'csr/measurement.json').exists()
    print(json.dumps({'verified_files':len(manifest['files']),'verified_physical_records':len(records),
                      'equal_coo_csr_image_pairs':len(pairs),'verified_coo_build_failures':len(failures),
                      'non_compressed_results':early,
                      'note':'保存資料の再計算。新しい学習・ビルド・実機測定は実行していない。'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
