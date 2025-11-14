from flask import Flask, render_template, redirect

# --- Initialization ---
app = Flask(__name__)

# --- Configuration for Sub-App Links ---
# The ports MUST match the ports where your individual Flask apps are running.
APP_CONFIG = {
    'malaria': 'http://127.0.0.1:5001',
    'tumor': 'http://127.0.0.1:5002',
    'heart': 'http://127.0.0.1:5003',
    'cancer': 'http://127.0.0.1:5004',
}

# --- Routes ---

@app.route('/')
def home():
    """Renders the main landing page."""
    # Pass the configuration to the HTML template so it can dynamically generate links.
    return render_template('index.html', apps=APP_CONFIG)

@app.route('/diagnostics/<app_name>')
def redirect_to_app(app_name):
    """
    Handles internal redirects to the externally running sub-applications.
    While the HTML template links directly, this provides a fallback or
    a clean way to handle these routes if needed in the future.
    """
    target_url = APP_CONFIG.get(app_name)
    if target_url:
        # Redirect the user's browser to the running sub-application.
        return redirect(target_url)
    
    # Handle case where an invalid app name is requested (e.g., 404)
    # Since we are just redirecting, we can redirect back home or show an error.
    return redirect('/')

# --- Run Server ---
if __name__ == '__main__':
    # The main Gateway App runs on the default Flask port 5000
    print("--------------------------------------------------------------------")
    print(f"Gateway App running on http://127.0.0.1:5000/")
    print("!!! ENSURE YOUR FOUR SUB-APPS ARE RUNNING ON PORTS 5001, 5002, 5003, 5004 !!!")
    print("--------------------------------------------------------------------")
    app.run(debug=True, port=5000)
