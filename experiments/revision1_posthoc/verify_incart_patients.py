"""Đối chiếu ánh xạ bản ghi -> bệnh nhân INCART (P14) với file .hea gốc trong incart.zip.
Chạy:  python verify_incart_patients.py "G:/My Drive/mitdb_extracted/incart.zip"
In ra các bản ghi lệch; ghi incart_hea_comments.csv để đối chiếu."""
import sys, re, zipfile, csv
groups = {1:(1,2),2:(3,5),3:(6,7),4:(8,8),5:(9,11),6:(12,14),7:(15,15),8:(16,17),9:(18,19),10:(20,22),11:(23,24),12:(25,26),13:(27,28),14:(29,32),15:(33,34),16:(35,37),
          17:(38,39),18:(40,41),19:(42,43),20:(44,46),21:(47,48),22:(49,50),23:(51,53),24:(54,56),25:(57,58),26:(59,61),27:(62,64),28:(65,67),29:(68,69),30:(70,71),31:(72,73),32:(74,75)}
exp = {f'I{i:02d}': p for p, (a, b) in groups.items() for i in range(a, b + 1)}
z = zipfile.ZipFile(sys.argv[1]); rows, bad = [], []
for n in sorted(z.namelist()):
    m = re.search(r'(I\d\d)\.hea$', n)
    if not m: continue
    txt = z.read(n).decode('latin-1'); com = ' | '.join(l.strip('# ').strip() for l in txt.splitlines() if l.startswith('#'))
    pm = re.search(r'patient\D{0,5}(\d+)', com, re.I)
    got = int(pm.group(1)) if pm else None; rows.append([m.group(1), exp[m.group(1)], got, com])
    if got is not None and got != exp[m.group(1)]: bad.append((m.group(1), exp[m.group(1)], got))
csv.writer(open('incart_hea_comments.csv', 'w', newline='', encoding='utf-8')).writerows([['record', 'expected_patient', 'hea_patient', 'comments']] + rows)
print('Số bản ghi đọc được:', len(rows), '| không tìm thấy số bệnh nhân:', sum(r[2] is None for r in rows), '| lệch:', bad)
