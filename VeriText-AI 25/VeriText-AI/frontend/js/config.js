// Frontend configuration. Edit these values to match your setup.
window.VERITEXT_CONFIG = {
  // URL of the FastAPI backend
  API_BASE_URL: "http://127.0.0.1:8000",

  // Client-side validation (the backend enforces its own limits too)
  MIN_WORDS: 10,
  MAX_CHARS: 200000,
  MAX_FILE_MB: 10,

  // The Contact form opens the visitor's mail app addressed to this address.
  // Replace with your own email address.
  CONTACT_EMAIL: "your-email@example.com",
};
