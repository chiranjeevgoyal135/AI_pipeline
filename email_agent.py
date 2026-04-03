"""Email Processing Agent.

An agent that handles communication by formatting the final content
and sending it as an email via Gmail SMTP.
"""

import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def email_agent(content: str, subject: str = "AI Agent Pipeline Report") -> str:
    """Send the generated content via email using Gmail SMTP.

    Args:
        content: The formatted report/content to send.
        subject: The email subject line.

    Returns:
        A status string indicating success or the specific error.
    """
    # SMTP details for Gmail
    smtp_server = "smtp.gmail.com"
    smtp_port = 465

    # Get credentials from environment variables
    sender_email = os.getenv("EMAIL_SENDER")
    sender_password = os.getenv("EMAIL_PASSWORD")
    recipient_email = os.getenv("EMAIL_RECIPIENT")

    # Validate that credentials are set and aren't placeholders
    if not all([sender_email, sender_password, recipient_email]):
        return "Error: Missing email configuration in .env. Please set EMAIL_SENDER, EMAIL_PASSWORD, and EMAIL_RECIPIENT."
    if sender_email == "your_email@gmail.com":
        return "Error: Please update the placeholder email credentials in your .env file."
        
    try:
        # Construct the email
        msg = EmailMessage()
        
        # Set plain text fallback, then add the HTML content
        msg.set_content("Please enable HTML viewing to see this report.")
        msg.add_alternative(content, subtype='html')
        
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = recipient_email

        # Connect tracking to SMTP server and send
        with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
            
        return f"Success: Email sent to {recipient_email}"
        
    except smtplib.SMTPAuthenticationError:
        return ("Error: Authentication failed. If using Gmail, make sure you use an "
                "'App Password' instead of your real account password, and that 2FA is enabled.")
    except Exception as e:
        return f"Error sending email: {type(e).__name__}: {e}"


if __name__ == "__main__":
    print("=" * 60)
    print("  Email Agent - Gmail SMTP Sender")
    print("=" * 60)
    
    print("\nEnter content to send (press Enter on an empty line to finish):")
    input_lines = []
    while True:
        line = input()
        if not line.strip() and not input_lines:
            break
        elif not line.strip() and input_lines:
            break
        input_lines.append(line)
        
    test_content = "\n".join(input_lines)
    
    if test_content.strip():
        print("\nSending email...")
        result = email_agent(test_content)
        print(f"\n{result}\n")
    else:
        print("No content provided.")
