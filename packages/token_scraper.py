import base64
import os
import requests
import json
import requests 
from getpass import getpass   
def __generate_header():
    
        username = input("Enter username: " )
        password = getpass("Enter password: ")
        
        """
        To Encode username & password strings into base64
        """
        sample_string = username + ":" + password
        sample_string_bytes = sample_string.encode("ascii")
        base64_bytes = base64.b64encode(sample_string_bytes)
        base64_string = base64_bytes.decode("ascii")
        
        credentials = {
            
            "accept": 'application/json',
            "Authorization": "Basic {}".format(base64_string),
            "Cache-Control": "no-cache, max-age=0",
            "Pragma" : "no-cache"
        }
        f = open("credentials",'w') 
        f.write(json.dumps(credentials))
        f.close()
        
        
def token(site):
    
    certificate = os.environ.get('REQUESTS_CA_BUNDLE','ca-bundle.crt')
    if os.path.exists(certificate):
        os.environ['REQUESTS_CA_BUNDLE'] = certificate
    else:
        print("Certificate not found") 
        
    
    file = os.path.join(os.getcwd(), "credentials")  
    if(os.path.isfile(file)):
        x = open("credentials", "r" )
        credentials = eval(x.read())
        
    else:
        credentials = __generate_header()
        x = open("credentials", "r" )
        credentials = eval(x.read())

    
         
    
    url = site + "/auth/token"
    
    reqs = requests.session().get(url ,headers=credentials)
    
    if(reqs.status_code == 200):
        return reqs.text
    else:
        os.remove("credentials") 
        print("Invalid password or username ")


    
