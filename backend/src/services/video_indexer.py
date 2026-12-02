import os
import time
import logging
import requests
import yt_dlp  
from azure.identity import DefaultAzureCredential

logger = logging.getLogger("video-indexer")

class VideoIndexerService:
    def __init__(self):
        self.account_id = os.getenv("AZURE_VI_ACCOUNT_ID")
        self.location = os.getenv("AZURE_VI_LOCATION")
        self.subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
        self.resource_group = os.getenv("AZURE_RESOURCE_GROUP")
        self.vi_name = os.getenv("AZURE_VI_NAME", "compliance-project-001")
        self.credential = DefaultAzureCredential()

    def get_access_token(self):
        """Generates an ARM Access Token."""
        try:
            token_object = self.credential.get_token("https://management.azure.com/.default")
            return token_object.token
        except Exception as e:
            logger.error(f"Failed to get Azure Token: {e}")
            raise

    def get_account_token(self, arm_access_token):
        """Exchanges ARM token for Video Indexer Account Token."""
        url = (
            f"https://management.azure.com/subscriptions/{self.subscription_id}"
            f"/resourceGroups/{self.resource_group}"
            f"/providers/Microsoft.VideoIndexer/accounts/{self.vi_name}"
            f"/generateAccessToken?api-version=2024-01-01"
        )
        headers = {"Authorization": f"Bearer {arm_access_token}"}
        payload = {"permissionType": "Contributor", "scope": "Account"}
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code != 200:
            raise Exception(f"Failed to get VI Account Token: {response.text}")
        return response.json().get("accessToken")

    def get_vi_token(self):
        """ARM token -> Video Indexer account token (valid ~1 hour)."""
        return self.get_account_token(self.get_access_token())

    # --- Download from YouTube ---
    def download_youtube_video(self, url, output_path="temp_video.mp4"):
        """
        Downloads a YouTube video to a local file.
        Returns (local_path, video_info) where video_info = {"title", "description", "tags"}.
        """
        logger.info(f"Downloading YouTube video: {url}")
        
        ydl_opts = {
         'format': 'best',
         'outtmpl': output_path, # output template
         'quiet': False,
         'no_warnings': False,
    # Add these options:
         'extractor_args': {'youtube': {'player_client': ['android', 'web']}},
         'http_headers': {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

}
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # extract_info(download=True) downloads AND returns the metadata in one call.
                info = ydl.extract_info(url, download=True)
            logger.info("Download complete.")

            # Disclosures like "#ad" or "Paid partnership" often live in the description.
            video_info = {
                "title": info.get("title", ""),
                "description": info.get("description", ""),
                "tags": info.get("tags") or [],
                # Who posted it: helps tell an official brand ad from an influencer post.
                "uploader": info.get("uploader", ""),
                "channel": info.get("channel", ""),
                "channel_id": info.get("channel_id", ""),
            }
            return output_path, video_info
        except Exception as e:
            raise Exception(f"YouTube Download Failed: {str(e)}")

    # --- UPDATED FUNCTION: Upload Local File ---
    def upload_video(self, video_path, video_name):
        """Uploads a LOCAL FILE to Azure Video Indexer."""
        arm_token = self.get_access_token()
        vi_token = self.get_account_token(arm_token)

        api_url = f"https://api.videoindexer.ai/{self.location}/Accounts/{self.account_id}/Videos"
        
        params = {
            "accessToken": vi_token,
            "name": video_name,
            "privacy": "Private",
            "indexingPreset": "Default",
            # We removed "videoUrl" because we are sending a file payload instead
        }
        
        logger.info(f"Uploading file {video_path} to Azure...")
        
        # Open the file in binary mode and stream it to Azure
        with open(video_path, 'rb') as video_file:
            files = {'file': video_file}
            response = requests.post(api_url, params=params, files=files)
        
        # raise_for_status() raises requests.HTTPError (with the status code) for 4xx/5xx,
        # so the graph's RetryPolicy can retry 429/5xx but not permanent errors like 401/400.
        if response.status_code != 200:
            logger.error(f"Azure Upload Failed ({response.status_code}): {response.text}")
            response.raise_for_status()

        return response.json().get("id")

    def wait_for_processing(self, video_id, max_wait_seconds=900, poll_seconds=30):
        """Polls status until complete. Raises a clear error after max_wait_seconds."""
        logger.info(f"Waiting for video {video_id} to process...")
        url = f"https://api.videoindexer.ai/{self.location}/Accounts/{self.account_id}/Videos/{video_id}/Index"

        # Get the token once and reuse it; it is valid ~1 hour, so we only refresh on 401.
        vi_token = self.get_vi_token()
        start = time.time()

        while time.time() - start < max_wait_seconds:
            response = requests.get(url, params={"accessToken": vi_token})

            if response.status_code == 401:
                logger.info("VI token expired, refreshing...")
                vi_token = self.get_vi_token()
                continue
            response.raise_for_status()

            data = response.json()
            state = data.get("state")
            if state == "Processed":
                return data
            elif state == "Failed":
                raise Exception("Video Indexing Failed in Azure.")
            elif state == "Quarantined":
                raise Exception("Video Quarantined (Copyright/Content Policy Violation).")

            logger.info(f"Status: {state}... waiting {poll_seconds}s")
            time.sleep(poll_seconds)

        raise TimeoutError(
            f"Video {video_id} was not processed within {max_wait_seconds}s. "
            f"Check it in the Video Indexer portal."
        )

    @staticmethod
    def _to_seconds(vi_time):
        """Video Indexer time '0:00:45.12' -> 45 (whole seconds)."""
        hours, minutes, seconds = vi_time.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + int(float(seconds))

    def _segments(self, vi_json, insight_type):
        """Turns VI 'transcript' or 'ocr' insights into [{"seconds", "time", "text"}], sorted by time."""
        segments = []
        for v in vi_json.get("videos", []):
            for insight in v.get("insights", {}).get(insight_type, []):
                instances = insight.get("instances") or [{"start": "0:00:00"}]
                seconds = self._to_seconds(instances[0]["start"])
                segments.append({
                    "seconds": seconds,
                    "time": f"{seconds // 60:02d}:{seconds % 60:02d}",  # mm:ss
                    "text": insight.get("text", ""),
                })
        return sorted(segments, key=lambda s: s["seconds"])

    def extract_data(self, vi_json):
        """Parses the JSON into our State format (with mm:ss timestamps)."""
        transcript_segments = self._segments(vi_json, "transcript")
        ocr_segments = self._segments(vi_json, "ocr")

        return {
            "transcript_segments": transcript_segments,
            "ocr_segments": ocr_segments,
            # Plain-text versions for prompts; "[00:45] text" lets the LLM quote timestamps.
            "transcript": "\n".join(f"[{s['time']}] {s['text']}" for s in transcript_segments),
            "ocr_text": [f"[{s['time']}] {s['text']}" for s in ocr_segments],
            "video_metadata": {
                "duration": vi_json.get("summarizedInsights", {}).get("duration", {}).get("seconds"),
                "platform": "youtube"
            }
        }