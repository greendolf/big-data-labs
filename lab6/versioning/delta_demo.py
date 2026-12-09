"""Create two Delta Lake versions from the Lab 5 replay and verify time travel."""
import json
import uuid
from pathlib import Path
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

root = Path(__file__).resolve().parents[2]
source = root / 'lab5' / 'flink' / 'models' / 'replay.jsonl'
destination = root / 'lab6' / 'runtime' / ('delta-demo-' + uuid.uuid4().hex[:8])
rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()[:100]]
data = [{'device': str(row['Device_Name']), 'label': int(row['label'])} for row in rows]
write_deltalake(str(destination), pa.Table.from_pylist(data[:50]), mode='error')
write_deltalake(str(destination), pa.Table.from_pylist(data[50:]), mode='append')
first = DeltaTable(str(destination), version=0)
latest = DeltaTable(str(destination))
result = {'version_0': first.version(), 'rows_version_0': first.to_pyarrow_table().num_rows,
          'latest_version': latest.version(), 'rows_latest': latest.to_pyarrow_table().num_rows,
          'source': 'lab5/flink/models/replay.jsonl', 'scope': 'local Delta Lake, delta-rs'}
assert result['rows_version_0'] == 50 and result['rows_latest'] == 100
print(json.dumps(result, ensure_ascii=False, indent=2))
