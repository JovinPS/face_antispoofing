from insightface.app import FaceAnalysis
import cx_Oracle
import requests
import sys
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from insightface.utils import face_align
import cv2
import warnings
from cdcn_predict import LiveSpoofPredictor
from time import sleep

warnings.filterwarnings(
    "ignore",
    message=".*`rcond` parameter will change.*",
    category=FutureWarning,
    module="insightface.utils.transform"
)

def return_kpmg_password():
    db_url = 'https://rdservices.manopuram.net/get_password'
    data = {
        'username': 'kpmg'  
    }

    response = requests.post(db_url, json=data,verify=False)

    if response.status_code == 200:
        result=response.json()
        password=result['password']
        return password
    else:
        print(f"Error: {response.status_code} - {response.text}")

def preprocess_blob_image(blob):
    """
    Converts Oracle BLOB to OpenCV image (numpy.ndarray)
    Returns None if image is invalid or cannot be decoded
    """

    if blob is None:
        print("Blob is none")
        return None

    try:
        # Step 1: Read BLOB → bytes
        if hasattr(blob, "read"):  # cx_Oracle.LOB
            blob = blob.read()

        if not blob:
            print("nothing in blob after reading")
            return None

        # Step 2: bytes → numpy array
        img_array = np.frombuffer(blob, dtype=np.uint8)

        # Step 3: Decode image (BGR format)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        #img=cv2.resize(img,(640,640), interpolation=cv2.INTER_CUBIC)

        # Step 4: Validate decoded image
        if img is None or img.size == 0:
            print("processed image is None")
            return None

        return img

    except cx_Oracle.DatabaseError as db_err:
        #FATAL: DB / DB-link error → MUST retry
        print(f"Database error while reading image BLOB: {db_err}")
        raise  

    except Exception as img_err:
        #NON-fatal: corrupt image, decode failure, etc.
        print(f"Image preprocessing failed (non-fatal): {img_err}")
        return None


def bbox_area(b):
    x1, y1, x2, y2, _ = b
    return max(0, (x2 - x1)) * max(0, (y2 - y1))

def verify(cust_image):
    result = "Success"
    liveness=predictor.predict(cust_image, threshold_liveness, return_map=True) 
    if(liveness["Status"]=="No face detected"):
        result = "black/blank/faded photo"
    # elif(liveness["Status"]=="Multiple faces detected"):
    #     result = "Multiple faces detected"
    elif(liveness["Status"]=="No image found"):
        result = "No image found"
    elif(liveness["Status"]=="success"):
        live_result=liveness["prediction"]["label"]
        if(live_result!="LIVE"):
            result = "Image not live"
    return result

def get_connection():
    kpmg_password = return_kpmg_password()
    return cx_Oracle.connect("username", kpmg_password, "database")

def process(BATCH_SIZE):

    select_sql = """
select cust_id,
    APISummary,
   Liveness,
   FACEMATCH,
    Cust_image,
  Status,
   TRADATE,
   Pledge_no from  ( SELECT p.cust_id,
    p.APISummary,
    p.Liveness,
    p.FACEMATCH,
    p.Cust_image,
    p.Status,
    p.TRADATE,
    p.Pledge_no,
    row_number() over (partition by p.PLEDGE_NO,p.STATUS,p.CUST_ID,p.APISummary order by p.TRADATE desc) ty
      FROM mana0809.tbl_customer_facematch_check@uatr_backup2 p
       WHERE trunc(p.TRADATE) = trunc(sysdate) - 1
        and p.status=1
        and p.APISummary = 'pass'
       AND NOT EXISTS
     (SELECT 1
              FROM customer_pledge_fakeimage_log q
             WHERE q.cust_id = p.cust_id
              AND q.pledge_no = p.Pledge_no
               AND q.tra_date = p.TRADATE
               AND trunc(q.tra_date) = trunc(sysdate) - 1))
               where ty=1
               order by TRADATE desc
    """

    insert_sql = """
        INSERT INTO customer_pledge_fakeimage_log
        (cust_id, cust_image, pledge_no, tra_date, result)
        VALUES (:1, :2, :3, :4, :5)
    """

    conn = None
    select_cursor = None
    insert_cursor = None

    try:
        conn = get_connection()

        select_cursor = conn.cursor()
        insert_cursor = conn.cursor()

        select_cursor.execute(select_sql)

        while True:
            rows = select_cursor.fetchmany(BATCH_SIZE)
            if not rows:
                break

            data_to_insert = []

            for row in rows:
                try:
                    cust_id   = row[0]
                    blob_img  = row[4]
                    pledge_no = row[7]
                    tra_date  = row[6]

                    img = preprocess_blob_image(blob_img)
                    result = verify(img)

                    # if result != "Success":
                    #     data_to_insert.append(
                    #         (cust_id, blob_img, pledge_no, tra_date, result)
                    #     )
                    # else:
                    #     data_to_insert.append(
                    #         (cust_id, None, pledge_no, tra_date, result)
                    #     )

                    data_to_insert.append(
                        (cust_id, blob_img, pledge_no, tra_date, result)
                    )

                except cx_Oracle.DatabaseError:
                    raise

                except Exception as img_err:
                    print(f"Image processing failed for cust_id {row[0]}: {img_err}")
                    continue

            if data_to_insert:
                insert_cursor.executemany(
                    insert_sql,
                    data_to_insert,
                    batcherrors=True
                )
                conn.commit()
                print(f"Inserted {len(data_to_insert)} rows in this batch")
            else:
                print("Skipping batch — no rows to insert")

    finally:
        if select_cursor:
            select_cursor.close()
        if insert_cursor:
            insert_cursor.close()
        if conn:
            conn.close()


# Load antelopeV2 model suite 
face_analyzer = FaceAnalysis(name='antelopev2', root=r"D:\Projects\01. Face Recognition\Face_recog_project", providers=['CPUExecutionProvider'])
face_analyzer.prepare(ctx_id=0, det_thresh=0.3, det_size=(224, 224))
detector = face_analyzer.models['detection']
threshold=0.4
threshold_liveness=0.114908

predictor = LiveSpoofPredictor(
    detector,
    checkpoint_path=r"D:\Projects\10. crf 133588_faceantispoofing\CDCN_finetune_improved_best.pth"
)

BATCH_SIZE = 300
MAX_RETRIES = 6

for attempt in range(MAX_RETRIES):
    print(f"Starting attempt {attempt + 1}...")
    try:
        process(BATCH_SIZE)
        process(BATCH_SIZE) #inorder to process residual data in the very end
        print("Job completed successfully")
        sys.exit(0)   # Explicit success
    except Exception as e:
        print(f"Attempt {attempt + 1} failed: {e}")
        sleep(30)
else:
    print("Job failed after maximum retries")
    sys.exit(1)       # Explicit failure