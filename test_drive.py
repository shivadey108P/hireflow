from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

import os
from dotenv import load_dotenv

load_dotenv()

dir = os.listdir('data')
FOLDER_ID = os.getenv("DRIVE_LOC")

resumes = [f"data/{file}" for file in dir]

SERVICE_ACCOUNT_FILE = "protean-buffer-340207-117c774fdc04.json"

SCOPES = ["https://www.googleapis.com/auth/drive"]

credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE,
    scopes=SCOPES
)

service = build(
    'drive',
    'v3',
    credentials=credentials
)

print("✅ Connected to google drive")

for file in resumes:
    #file metadata
    file_metadata = {
        "name": os.path.basename(file),
        "parents": [FOLDER_ID]
    }
    
    #pdf file
    media = MediaFileUpload(
        file,
        mimetype='application/pdf'
    )
    
    #Upload
    uploaded_file = (service.files().create(
        body = file_metadata,
        media_body = media,
        fields = 'id,name'
    ).execute())
    
    print('Upload Successful')
    print(f"File name: {uploaded_file['name']}")
    print(f"File ID: {uploaded_file['id']}")
    
    
    
    
