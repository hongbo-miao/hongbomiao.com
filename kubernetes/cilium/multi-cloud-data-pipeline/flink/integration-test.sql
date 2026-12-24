SET 'execution.target' = 'local';
SET 'execution.runtime-mode' = 'batch';
SET 'table.dml-sync' = 'true';
SET 'sql-client.execution.result-mode' = 'tableau';
CREATE CATALOG paimon WITH ('type' = 'paimon', 'warehouse' = 'file:/tmp/paimon');
CREATE TABLE paimon.`default`.readings (id INT PRIMARY KEY NOT ENFORCED, reading DOUBLE);
INSERT INTO paimon.`default`.readings VALUES (1, 20.5), (2, 21.5);
SELECT * FROM paimon.`default`.readings;
