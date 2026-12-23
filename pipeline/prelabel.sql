-- Pre-label EPP en lote: el warehouse lee los JPG del volumen y llama al endpoint con ai_query.
-- Infiere solo lo que listan manifest.json y frames.json (job frames); prelabel.py arma los lotes.
-- Parámetros: :catalog, :schema, :prefix, :endpoint, :batch_id ({{job.run_id}}).

CREATE TABLE IF NOT EXISTS IDENTIFIER(:catalog || '.' || :schema || '.' || :prefix || '_prelabels') (
  path STRING, frame_id STRING, pred STRING, model_version STRING, batch_id STRING, error STRING
);

-- Repair runs reuse {{job.run_id}}: drop the earlier attempt so each batch holds one set of rows.
DELETE FROM IDENTIFIER(:catalog || '.' || :schema || '.' || :prefix || '_prelabels') WHERE batch_id = :batch_id;

INSERT INTO IDENTIFIER(:catalog || '.' || :schema || '.' || :prefix || '_prelabels')
WITH listed AS (
  SELECT id, path FROM read_files(
    '/Volumes/' || :catalog || '/' || :schema || '/' || :prefix || '_images/samples/manifest.json',
    format => 'json', multiLine => true)
  WHERE `group` = 'epp' AND split IN ('batch', 'train', 'interactive')
    AND id NOT IN ('obra_02', 'obra_03', 'obra_05')  -- controles ciegos: CONTROLS en config.py
  UNION ALL
  SELECT id, path FROM read_files(
    '/Volumes/' || :catalog || '/' || :schema || '/' || :prefix || '_images/samples/frames/frames.json',
    format => 'json', multiLine => true)
),
images AS (
  -- shortcut: lists every JPG in the volume before the join; fine for the demo's ~50 files,
  -- read only the listed folders once the volume holds real footage.
  SELECT regexp_replace(path, '^dbfs:', '') AS path, content FROM read_files(
    '/Volumes/' || :catalog || '/' || :schema || '/' || :prefix || '_images/',
    format => 'binaryFile', pathGlobFilter => '*.jpg', recursiveFileLookup => true)
),
replies AS (
  SELECT listed.path, listed.id AS frame_id,
         -- base64() parte la salida en líneas y el endpoint la rechaza ("Only base64 data is allowed").
         ai_query(:endpoint, named_struct('image_b64', regexp_replace(base64(content), '[\\r\\n]', '')),
                  returnType => 'STRING', failOnError => false) AS reply
  FROM listed JOIN images USING (path)
)
SELECT path, frame_id, reply.result AS pred, :endpoint AS model_version, :batch_id AS batch_id,
       reply.errorMessage AS error
FROM replies;
