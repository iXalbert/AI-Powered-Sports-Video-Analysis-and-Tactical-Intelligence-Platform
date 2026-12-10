import { initializeApp } from "firebase/app";
import {
  getAuth,
  GoogleAuthProvider,
  signInWithPopup,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signOut,
} from "firebase/auth";
import {
  getFirestore,
  collection,
  doc,
  setDoc,
  getDocs,
  query,
  orderBy,
  serverTimestamp,
} from "firebase/firestore";

const firebaseConfig = {
  apiKey: "AIzaSyC3lePwSdKG4hWSzSNFGe2Rr8ZQnINg18s",
  authDomain: "licenta-870f5.firebaseapp.com",
  projectId: "licenta-870f5",
  storageBucket: "licenta-870f5.firebasestorage.app",
  messagingSenderId: "360672525250",
  appId: "1:360672525250:web:2069aa83165dde6d8c745b",
  measurementId: "G-RSZ1KSLV80",
};

const app = initializeApp(firebaseConfig);
export const auth = getAuth(app);
export const db = getFirestore(app);
const googleProvider = new GoogleAuthProvider();

export const loginWithGoogle = () => signInWithPopup(auth, googleProvider);
export const loginWithEmail = (email, pass) => signInWithEmailAndPassword(auth, email, pass);
export const registerWithEmail = (email, pass) => createUserWithEmailAndPassword(auth, email, pass);
export const logoutUser = () => signOut(auth);

export async function saveSessionToFirestore(userId, sessionPayload) {
  if (!userId || !sessionPayload?.session_id) return;
  const ref = doc(db, "users", userId, "sessions", sessionPayload.session_id);
  await setDoc(
    ref,
    {
      session_id: sessionPayload.session_id,
      video_title: sessionPayload.video_title || "Match Clip",
      sport: sessionPayload.sport || "Fotbal (Football)",
      model_used: sessionPayload.model_used || "yolov8n.pt",
      tracker_used: sessionPayload.tracker_used || "bytetrack.yaml",
      team_a: sessionPayload.stats?.teams?.["0"]?.name || "Team A",
      team_b: sessionPayload.stats?.teams?.["1"]?.name || "Team B",
      duration_sec: sessionPayload.stats?.video_info?.analyzed_duration_sec || 0,
      status: "Completed",
      created_at: serverTimestamp(),
      full_payload: JSON.stringify(sessionPayload),
    },
    { merge: true }
  );
}

export async function loadUserSessionsFromFirestore(userId) {
  if (!userId) return [];
  const q = query(collection(db, "users", userId, "sessions"), orderBy("created_at", "desc"));
  const snap = await getDocs(q);
  return snap.docs.map((d) => d.data());
}