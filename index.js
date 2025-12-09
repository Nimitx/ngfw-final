require('dotenv').config();
const https = require('https');
const express = require('express');
const cors = require('cors');
const fs = require('fs');

const app = express();
app.use(express.json());
app.use(cors());
app.use(express.raw({ type: '*/*' }));

// Load environment variables
const PORT = process.env.PORT || 9443;
const TLS_KEY_PATH = process.env.TLS_KEY_PATH;
const TLS_CERT_PATH = process.env.TLS_CERT_PATH;

// Check certificate files
if (!fs.existsSync(TLS_KEY_PATH) || !fs.existsSync(TLS_CERT_PATH)) {
  console.error("❌ TLS certificate files not found. Please add backend-key.pem & backend-cert.pem.");
  process.exit(1);
}

const tlsOptions = {
  key: fs.readFileSync(TLS_KEY_PATH),
  cert: fs.readFileSync(TLS_CERT_PATH),
  requestCert: false,
  rejectUnauthorized: false, // Change to true in real production with CA-signed cert
};

// ------------ ROUTES -----------------

app.get('/info', (req, res) => {
  res.json({
    service: "Production Dummy HTTPS Backend",
    docs: ["/info", "/profile", "/admin/secret", "/honeypot/db-export"],
    time: new Date().toISOString(),
  });
});

app.get('/profile', (req, res) => {
  res.json({
    profile: {
      userId: req.headers["x-user-id"] || "anonymous",
      role: req.headers["x-user-role"] || "guest",
    },
    note: "Simulated profile data",
    time: new Date().toISOString(),
  });
});

app.get('/admin/secret', (req, res) => {
  res.json({
    secret: "TOP SECRET ADMIN DATA",
    sensitive: true,
    timestamp: new Date().toISOString(),
  });
});

app.get('/honeypot/db-export', (req, res) => {
  console.log("[HONEYPOT] TRAPPED:", req.headers["x-user-id"], req.socket.remoteAddress);
  res.json({
    warning: "Honeypot endpoint accessed!",
    fakeDump: { dbPassword: "fakeadminpass", users: ["alice", "bob", "charlie"] },
    timestamp: new Date().toISOString(),
  });
});

// ------------ START SERVER -----------------

https.createServer(tlsOptions, app).listen(PORT, () => {
  console.log(`🚀 Backend HTTPS server running at https://localhost:${PORT}`);
  console.log("Available endpoints: /info, /profile, /admin/secret, /honeypot/db-export");
});
