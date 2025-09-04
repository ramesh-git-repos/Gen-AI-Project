import os
import base64
import hmac
import hashlib
import logging
import requests
import json
import time
from datetime import datetime
from cryptography import x509
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.hazmat.primitives.serialization import PublicFormat

class DocumentIntelligenceServiceIntegration:
    def __init__(self, config):
        self.diLogger = logging.getLogger("com.genai.DI")
        # Configuration values
        self.APIS_URL = config.get("DEFAULT", "APIS_URL", fallback="")
        self.APMID = config.get("DEFAULT", "APMID", fallback="")
        self.CONSUMER_APP_NAME = config.get("DEFAULT", "CONSUMER_APP_NAME", fallback="")
        self.SECRETKEY = config.get("DEFAULT", "SECRETKEY", fallback="")
        self.USERNAME = config.get("DEFAULT", "USERNAME_API", fallback="")
        self.APINAME = config.get("DEFAULT", "APINAME", fallback="")
        self.API_GATEWAY_CERTIFICATE_PATH = config.get("DEFAULT", "API_GATEWAY_CERTIFICATE_PATH", fallback="")
        self.AUTH_EMAIL = config.get("DEFAULT", "AUTH_EMAIL", fallback="")
        self.AUTH_PASSWORD = config.get("DEFAULT", "AUTH_PASSWORD", fallback="")
        self.AUTH_ENCRYPTION_KEY = config.get("DEFAULT", "AUTH_ENCRYPTION_KEY", fallback="")
        self.APP_IDENTIFIER = config.get("DEFAULT", "APP_IDENTIFIER", fallback="")
        self.AZURE_DOCSERVICE_ENDPOINT = config.get("DEFAULT", "AZURE_DOCSERVICE_ENDPOINT", fallback="")
        self.AZURE_DOCSERVICE_KEY = config.get("DEFAULT", "AZURE_DOCSERVICE_KEY", fallback="")

    def get_current_date(self):
        date = datetime.utcnow().strftime('%a, %d %b %Y %H:%M:%S GMT')
        self.diLogger.info(f"Generated current date: {date}")
        return date

    def generateDataString(self, date):
        dataString = f"Date: {date}\nAPMID: {self.APMID}\nconsumerAppName: {self.CONSUMER_APP_NAME}\napiName: {self.APINAME}"
        self.diLogger.info(f"Generated data string: {dataString}")
        return dataString

    def generateHmacString(self, data):
        hmac_obj = hmac.new(self.SECRETKEY.encode('utf-8'), data.encode('utf-8'), hashlib.sha256)
        hmacString = base64.b64encode(hmac_obj.digest()).decode('utf-8')
        self.diLogger.info(f"Generated HMAC string: {hmacString}")
        return hmacString

    @staticmethod
    def generateGenAIHmacString(key, data):
        hmac_obj = hmac.new(key.encode('utf-8'), data.encode('utf-8'), hashlib.sha256)
        hmacString = hmac_obj.hexdigest()
        return hmacString

    def generateApiGatewayAuthString(self, hmacString, date):
        apiGatewayAuthString = f'hmac username="{self.USERNAME}", algorithm="hmac-sha256",headers="Date APMID consumerAppName apiName", signature="{hmacString}"'
        self.diLogger.info(f"Generated API Gateway Auth String: {apiGatewayAuthString}")
        return apiGatewayAuthString

    def generateApiGatewayHeaders(self, apiGatewayAuthString, date):
        headers = {
            "User-Agent": "PostmanRuntime/7.29.0",
            "Date": date,
            "APMID": self.APMID,
            "consumerAppName": self.CONSUMER_APP_NAME,
            "apiName": self.APINAME,
            "Authorization": apiGatewayAuthString
        }
        self.diLogger.info(f"Generated API Gateway Headers: {headers}")
        return headers

    def createHttpClient(self):
        session = requests.Session()
        if self.API_GATEWAY_CERTIFICATE_PATH and os.path.exists(self.API_GATEWAY_CERTIFICATE_PATH):
            session.verify = self.API_GATEWAY_CERTIFICATE_PATH
        else:
            session.verify = True
        return session

    def authenticate(self):
        genaiAuthEndpoint = f"{self.APIS_URL}api/v1.0/auth"
        authData = {
            "email": self.AUTH_EMAIL,
            "password": self.AUTH_PASSWORD,
            "app_identifier": self.APP_IDENTIFIER
        }
        try:
            authJsonData = json.dumps(authData)
            authJsonDataString = authJsonData.replace('":"', '": "').replace('","', '", "')
            authSignature = self.generateGenAIHmacString(self.AUTH_ENCRYPTION_KEY, authJsonDataString)
            genaiAuthHeader = {"Signature": authSignature}

            date = self.get_current_date()
            dataString = self.generateDataString(date)
            hmacString = self.generateHmacString(dataString)
            apiGatewayAuthString = self.generateApiGatewayAuthString(hmacString, date)
            apiGatewayHeaders = self.generateApiGatewayHeaders(apiGatewayAuthString, date)
            finalAuthApiHeader = {**genaiAuthHeader, **apiGatewayHeaders, "Content-Type": "application/json"}

            client = self.createHttpClient()
            self.diLogger.info(f"Auth Request Body: {authJsonData}")
            self.diLogger.info(f"Final Auth API Headers: {finalAuthApiHeader}")

            response = client.post(genaiAuthEndpoint, headers=finalAuthApiHeader, data=authJsonData)
            if response.status_code != 200:
                raise Exception(f"Unexpected code {response.status_code}")

            authApiResponse = response.json()
            self.diLogger.info(f"Auth Response Body: {authApiResponse}")

            if authApiResponse.get("status") == 200:
                data = str(authApiResponse.get("data"))
                result = {"data": data}
                return result
            else:
                errorMessage = authApiResponse.get("message", "Unknown error")
                result = {"error": errorMessage}
                return result
        except Exception as e:
            self.diLogger.error(f"Error: {str(e)}")
            result = {"error": str(e) if str(e) else "Unknown error"}
            return result

    def analyzeFormResult(self, pdfBytes):
        formUrl = f"{self.APIS_URL}formrecognizer/documentModels/prebuilt-layout:analyze?api-version=2023-07-31"
        try:
            date = self.get_current_date()
            dataString = self.generateDataString(date)
            hmacString = self.generateHmacString(dataString)
            apiGatewayAuthString = self.generateApiGatewayAuthString(hmacString, date)
            apiGatewayHeaders = self.generateApiGatewayHeaders(apiGatewayAuthString, date)

            docIntelligenceHeader = {
                "Content-Type": "application/pdf",
                "Ocp-Apim-Subscription-Key": self.AZURE_DOCSERVICE_KEY
            }
            finalAuthApiHeader = {**docIntelligenceHeader, **apiGatewayHeaders}

            self.diLogger.info(f"Generated headers for form analysis: {finalAuthApiHeader}")

            client = self.createHttpClient()
            response = client.post(formUrl, headers=finalAuthApiHeader, data=pdfBytes)
            responseCode = response.status_code
            self.diLogger.info(f"Received response with status code: {responseCode}")

            if responseCode != 202:
                return {
                    "status": "error",
                    "error": {
                        "code": str(responseCode),
                        "message": response.text
                    }
                }

            operationLocation = response.headers.get("apim-request-id")
            responseUrl = f"{self.APIS_URL}formrecognizer/documentModels/prebuilt-layout/analyzeResults/{operationLocation}?api-version=2023-07-31"
            self.diLogger.info(f"Polling for results at URL: {responseUrl}")

            pollingInterval = 1
            maxInterval = 10
            maxAttempts = 10
            attempt = 0

            while attempt < maxAttempts:
                pollResponse = client.get(responseUrl, headers=finalAuthApiHeader)
                pollCode = pollResponse.status_code
                self.diLogger.info(f"Polling response status code: {pollCode}")

                if pollCode != 200:
                    errorMessage = pollResponse.text
                    self.diLogger.error(f"Error response during polling: {errorMessage}")
                    return {
                        "status": "error",
                        "error": {
                            "code": str(pollCode),
                            "message": errorMessage
                        }
                    }
                resultJson = pollResponse.json()
                status = resultJson.get("status")
                self.diLogger.info(f"Polling response status: {status}")

                if status == "succeeded":
                    analyzeResultJson = resultJson.get("analyzeResult")
                    finalOutput = {
                        "status": "succeeded",
                        "analyzeResult": analyzeResultJson
                    }
                    self.diLogger.info(f"Form analysis succeeded. Returning results: {analyzeResultJson}")
                    return finalOutput
                elif status == "failed":
                    self.diLogger.error("Form analysis failed")
                    return {
                        "status": "error",
                        "error": {
                            "code": "AnalysisFailed",
                            "message": "The analysis failed. Check document format or logs."
                        }
                    }
                attempt += 1
                time.sleep(pollingInterval)
                pollingInterval = min(pollingInterval * 2, maxInterval)

            self.diLogger.error("Polling timed out before the analysis was completed.")
            return {
                "status": "error",
                "error": {
                    "code": "Timeout",
                    "message": "Polling timed out before the analysis was completed."
                }
            }
        except Exception as e:
            self.diLogger.error(f"Unexpected error during form analysis: {str(e)}")
            return {
                "status": "error",
                "error": {
                    "code": "Exception",
                    "message": str(e)
                }
            }
